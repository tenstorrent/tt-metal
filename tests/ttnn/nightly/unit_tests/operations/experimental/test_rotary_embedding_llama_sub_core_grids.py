# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn

from tests.ttnn.utils_for_testing import assert_with_pcc
from tt_py_test_utils_common.utility_functions import skip_for_slow_dispatch

# Without placement each shape keeps more cores busy than two columns hold.
SHAPES = [
    # batch, n_heads, seq_len, head_dim
    (1, 8, 2048, 128),  # several sequence tiles per core (reload path)
    (1, 32, 64, 64),  # short sequence: cores also split the heads
    (3, 4, 256, 64),  # cores split the batch too
]


def _last_two_columns(device):
    grid = device.compute_with_storage_grid_size()
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(grid.x - 2, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})


def _last_and_first_columns(device):
    # Two ranges, last column first (a list keeps the order). Their bounding box is the whole grid.
    grid = device.compute_with_storage_grid_size()
    return ttnn.CoreRangeSet(
        [
            ttnn.CoreRange(ttnn.CoreCoord(grid.x - 1, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1)),
            ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, grid.y - 1)),
        ]
    )


def _trans_mat():
    # x @ trans_mat swaps each (even, odd) pair of a tile row and negates the new even element.
    trans_mat = torch.zeros(1, 1, ttnn.TILE_SIZE, ttnn.TILE_SIZE)
    trans_mat[..., torch.arange(0, ttnn.TILE_SIZE, 2), torch.arange(1, ttnn.TILE_SIZE, 2)] = 1
    trans_mat[..., torch.arange(1, ttnn.TILE_SIZE, 2), torch.arange(0, ttnn.TILE_SIZE, 2)] = -1
    return trans_mat


def _cos_sin(seq_len, head_dim):
    freqs = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles = torch.outer(torch.arange(seq_len).float(), freqs).repeat_interleave(2, dim=-1)
    return angles.cos().reshape(1, 1, seq_len, head_dim), angles.sin().reshape(1, 1, seq_len, head_dim)


def _inputs(device, batch, n_heads, seq_len, head_dim):
    torch.manual_seed(0)
    x = torch.randn(batch, n_heads, seq_len, head_dim).bfloat16().float()
    cos, sin = (t.bfloat16().float() for t in _cos_sin(seq_len, head_dim))
    trans_mat = _trans_mat()
    rotated = (x.reshape(*x.shape[:-1], -1, ttnn.TILE_SIZE) @ trans_mat[0, 0]).reshape(x.shape)
    expected = x * cos + rotated * sin
    kwargs = {"dtype": ttnn.bfloat16, "layout": ttnn.TILE_LAYOUT, "device": device}
    return [ttnn.from_torch(t, **kwargs) for t in (x, cos, sin, trans_mat)], expected


def _prefill(device, args, **kwargs):
    # Free a NaN tensor the size of the output first. DRAM is allocated first-fit, so the output gets its pages and a
    # tile the op skips reads NaN, not an earlier result.
    nan = torch.full(tuple(args[0].shape), float("nan"))
    ttnn.deallocate(ttnn.from_torch(nan, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device))
    return ttnn.to_torch(ttnn.experimental.rotary_embedding_llama(*args, is_decode_mode=False, **kwargs))


def _height_sharded(torch_tensor, device, shard_shape, num_cores):
    memory_config = ttnn.create_sharded_memory_config(
        shape=shard_shape,
        core_grid=ttnn.num_cores_to_corerangeset(num_cores, device.compute_with_storage_grid_size(), row_wise=True),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    return ttnn.from_torch(
        torch_tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config
    )


@pytest.mark.parametrize("batch, n_heads, seq_len, head_dim", SHAPES)
@pytest.mark.parametrize(
    "make_cores", [_last_two_columns, _last_and_first_columns], ids=["last_two_columns", "last_and_first_columns"]
)
@skip_for_slow_dispatch()
def test_rotary_embedding_llama_sub_core_grids(device, expect_error, make_cores, batch, n_heads, seq_len, head_dim):
    cores = make_cores(device)
    args, expected = _inputs(device, batch, n_heads, seq_len, head_dim)
    # Cache the unplaced program first: a placed call that reused it would be refused like the unplaced call below.
    unplaced = _prefill(device, args)

    # The only sub-device is the placement, so Metal refuses any kernel outside it.
    manager = device.create_sub_device_manager([ttnn.SubDevice([cores])], 0)
    device.load_sub_device_manager(manager)
    try:
        with expect_error(RuntimeError, "in no sub-device"):
            ttnn.experimental.rotary_embedding_llama(*args, is_decode_mode=False)
        # The second call hits the program cache.
        placed = [_prefill(device, args, sub_core_grids=cores) for _ in range(2)]
    finally:
        device.clear_loaded_sub_device_manager()
        device.remove_sub_device_manager(manager)

    for out in placed:
        assert_with_pcc(expected, out, 0.9997)
        assert torch.equal(out, unplaced)


@pytest.mark.parametrize("batch, n_heads, seq_len, head_dim", SHAPES)
@skip_for_slow_dispatch()
def test_rotary_embedding_llama_without_sub_core_grids(device, batch, n_heads, seq_len, head_dim):
    args, expected = _inputs(device, batch, n_heads, seq_len, head_dim)
    out = _prefill(device, args)
    # assert_with_pcc zeroes NaNs, so a few skipped tiles would pass it.
    assert not out.isnan().any()
    assert_with_pcc(expected, out, 0.9997)


@skip_for_slow_dispatch()
def test_rotary_embedding_llama_sub_core_grids_decode_raises(device, expect_error):
    args, _ = _inputs(device, 1, 8, 64, 64)
    with expect_error(RuntimeError, "sub_core_grids is not supported in decode mode"):
        ttnn.experimental.rotary_embedding_llama(*args, is_decode_mode=True, sub_core_grids=_last_two_columns(device))


@pytest.mark.parametrize("sharded", ["cos_sin", "trans_mat"])
@skip_for_slow_dispatch()
def test_rotary_embedding_llama_sub_core_grids_sharded_raises(device, expect_error, sharded):
    seq_len, head_dim = 64, 64
    (x, cos, sin, trans_mat), _ = _inputs(device, 1, 8, seq_len, head_dim)
    # Either one selects the prefill-sharded factory.
    if sharded == "cos_sin":
        torch_cos, torch_sin = _cos_sin(seq_len, head_dim)
        num_cores = seq_len // ttnn.TILE_SIZE
        cos = _height_sharded(torch_cos, device, (ttnn.TILE_SIZE, head_dim), num_cores)
        sin = _height_sharded(torch_sin, device, (ttnn.TILE_SIZE, head_dim), num_cores)
    else:
        trans_mat = _height_sharded(_trans_mat(), device, (ttnn.TILE_SIZE, ttnn.TILE_SIZE), 1)
    with expect_error(RuntimeError, "sub_core_grids is not supported with HEIGHT_SHARDED cos/sin or trans_mat"):
        ttnn.experimental.rotary_embedding_llama(
            x, cos, sin, trans_mat, is_decode_mode=False, sub_core_grids=_last_two_columns(device)
        )


@skip_for_slow_dispatch()
def test_rotary_embedding_llama_empty_sub_core_grids_raises(device, expect_error):
    args, _ = _inputs(device, 1, 8, 64, 64)
    with expect_error(RuntimeError, "sub_core_grids must not be empty"):
        ttnn.experimental.rotary_embedding_llama(*args, is_decode_mode=False, sub_core_grids=ttnn.CoreRangeSet([]))

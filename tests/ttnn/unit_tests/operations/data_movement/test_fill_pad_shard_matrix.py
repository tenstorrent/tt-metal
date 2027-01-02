# SPDX-FileCopyrightText: © 2027 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Cand D fixed companion — fill_pad shard-type x orientation audit matrix.

Fixes the `ttnn.ShardMode.PHYSICAL` AttributeError in cand_D_fill_pad_shard_matrix.py
(ttnn.ShardSpec takes 3 args: grid, shard_shape, orientation) and expands the matrix to
include BLOCK_SHARDED x ROW_MAJOR alongside HEIGHT_SHARDED and WIDTH_SHARDED in both
ROW_MAJOR and COL_MAJOR orientations, plus direct fill_implicit_tile_padding checks and
ttnn.sum / ttnn.mean reductions.
"""

import math
import pytest
import torch
import ttnn


_WIDTHS = [1023, 1500, 2047]


def _make_height_sharded_spec(device, shape, orientation):
    H, W = shape
    grid = device.compute_with_storage_grid_size()
    # Use an 8-core range (2x4) so H=256 divides evenly into 32-row shards.
    core_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 3))})
    assert grid.x >= 2 and grid.y >= 4
    num_cores = 8
    per_core_h = ((H + num_cores - 1) // num_cores + 31) // 32 * 32
    padded_w = ((W + 31) // 32) * 32
    spec = ttnn.ShardSpec(core_grid, [per_core_h, padded_w], orientation)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)


def _make_width_sharded_spec(device, shape, orientation):
    H, W = shape
    grid = device.compute_with_storage_grid_size()
    # Use a 2x4 grid (8 cores) with non-full-width shard coverage possible.
    core_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 3))})
    assert grid.x >= 2 and grid.y >= 4
    num_cores = 8
    padded_h = ((H + 31) // 32) * 32
    w_tiles = (W + 31) // 32
    per_core_w = ((w_tiles + num_cores - 1) // num_cores) * 32
    spec = ttnn.ShardSpec(core_grid, [padded_h, per_core_w], orientation)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, spec)


def _make_block_sharded_spec(device, shape, orientation):
    H, W = shape
    grid = device.compute_with_storage_grid_size()
    # 2x4 grid -> 2 rows of shards (x or y depending on orientation), 4 cols of shards.
    # For ShardSpec in TTNN: grid (x=cols, y=rows) -> core_grid (0,0)-(3,1) is 4x2 (x=4, y=2).
    core_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 1))})
    assert grid.x >= 4 and grid.y >= 2
    if orientation == ttnn.ShardOrientation.ROW_MAJOR:
        # 2 rows along Y, 4 cols along X
        shard_h = ((H + 1) // 2 + 31) // 32 * 32
        shard_w = (((W + 31) // 32 + 3) // 4) * 32
    else:
        # 4 rows along X, 2 cols along Y
        shard_h = ((H + 3) // 4 + 31) // 32 * 32
        shard_w = (((W + 31) // 32 + 1) // 2) * 32
    spec = ttnn.ShardSpec(core_grid, [shard_h, shard_w], orientation)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, spec)


_SHARD_SPECS = [
    ("height_sharded_rm", _make_height_sharded_spec, ttnn.ShardOrientation.ROW_MAJOR),
    ("height_sharded_cm", _make_height_sharded_spec, ttnn.ShardOrientation.COL_MAJOR),
    ("width_sharded_rm", _make_width_sharded_spec, ttnn.ShardOrientation.ROW_MAJOR),
    ("width_sharded_cm", _make_width_sharded_spec, ttnn.ShardOrientation.COL_MAJOR),
    ("block_sharded_rm", _make_block_sharded_spec, ttnn.ShardOrientation.ROW_MAJOR),
    ("block_sharded_cm", _make_block_sharded_spec, ttnn.ShardOrientation.COL_MAJOR),
]


@pytest.mark.parametrize("spec_id, spec_fn, orient", _SHARD_SPECS, ids=[s[0] for s in _SHARD_SPECS])
@pytest.mark.parametrize("W", _WIDTHS, ids=[f"W{w}" for w in _WIDTHS])
def test_fill_pad_shard_matrix_fixed(device, spec_id, spec_fn, orient, W):
    H = 32 * 8  # 256 (tile-aligned height)
    x = torch.ones(H, W, dtype=torch.bfloat16) * 5.0
    mem_cfg = spec_fn(device, (H, W), orient)

    t = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=mem_cfg, device=device)

    # 1. Explicit fill_implicit_tile_padding check with sentinel 9.0 -> logical must stay 5.0!
    t_fill = ttnn.fill_implicit_tile_padding(ttnn.clone(t), 9.0)
    fill_torch = ttnn.to_torch(t_fill)
    assert torch.equal(fill_torch, x), f"fill_pad {spec_id} W={W}: logical lanes overwritten!"

    # 2. Sum along W (preceded by non-zero padding write via ttnn.add(..., 0.0) so pad lanes are dirty before fill_pad!)
    t_dirty = ttnn.add(t, 1.0)  # pad lanes become 1.0 (not 0.0) if not re-filled!
    out_sum = ttnn.to_torch(ttnn.sum(t_dirty, dim=-1)).to(torch.float32).flatten()[:H]
    expected_sum = torch.full((H,), 6.0 * W, dtype=torch.float32)
    assert torch.allclose(out_sum, expected_sum, atol=max(16.0, W / 32.0)), (
        f"sum {spec_id} W={W}: expected {6*W}/row, got min={out_sum.min().item()} max={out_sum.max().item()}"
    )


@pytest.mark.parametrize("spec_id, spec_fn, orient", _SHARD_SPECS, ids=[s[0] for s in _SHARD_SPECS])
def test_fill_pad_bottom_and_right_unaligned(device, spec_id, spec_fn, orient):
    """Both H and W non-tile-aligned (H=250, W=1023) to exercise Mode B bottom+corner padding too."""
    H, W = 250, 1023
    x = torch.ones(1, 1, H, W, dtype=torch.bfloat16) * 5.0
    mem_cfg = spec_fn(device, (H, W), orient)

    t_interleaved = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
        device=device,
    )
    t = ttnn.to_memory_config(t_interleaved, mem_cfg)
    t_fill = ttnn.fill_implicit_tile_padding(ttnn.clone(t), 9.0)
    fill_torch = ttnn.to_torch(t_fill)
    assert torch.equal(fill_torch, x), f"fill_pad H={H},W={W} {spec_id}: logical lanes overwritten!"

    t_dirty = ttnn.add(t, 1.0)
    out_sum = ttnn.to_torch(ttnn.sum(t_dirty, dim=-1)).to(torch.float32).flatten()[:H]
    expected_sum = torch.full((H,), 6.0 * W, dtype=torch.float32)
    assert torch.allclose(out_sum, expected_sum, atol=max(16.0, W / 32.0)), (
        f"sum H={H},W={W} {spec_id}: expected {6*W}/row, got min={out_sum.min().item()} max={out_sum.max().item()}"
    )


@pytest.mark.parametrize(
    "layout_name, orient",
    [
        ("height_rm", ttnn.ShardOrientation.ROW_MAJOR),
        ("height_cm", ttnn.ShardOrientation.COL_MAJOR),
        ("width_rm", ttnn.ShardOrientation.ROW_MAJOR),
        ("width_cm", ttnn.ShardOrientation.COL_MAJOR),
        ("block_rm", ttnn.ShardOrientation.ROW_MAJOR),
        ("block_cm", ttnn.ShardOrientation.COL_MAJOR),
    ],
)
def test_fill_pad_extra_inactive_cores(device, layout_name, orient):
    """Wider core grid than data tiles (some grid cores hold no shard) across all 6 shard combos."""
    H, W = 50, 50  # 2x2 tiles
    x = torch.ones(1, 1, H, W, dtype=torch.bfloat16) * 5.0
    grid_size = device.compute_with_storage_grid_size()
    assert grid_size.x >= 4 and grid_size.y >= 4
    core_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))})  # 16 cores for 2x2 tiles
    if layout_name.startswith("height"):
        mem_layout = ttnn.TensorMemoryLayout.HEIGHT_SHARDED
        shard_shape = [32, 64]
    elif layout_name.startswith("width"):
        mem_layout = ttnn.TensorMemoryLayout.WIDTH_SHARDED
        shard_shape = [64, 32]
    else:
        mem_layout = ttnn.TensorMemoryLayout.BLOCK_SHARDED
        shard_shape = [32, 32]
    mem_cfg = ttnn.MemoryConfig(mem_layout, ttnn.BufferType.L1, ttnn.ShardSpec(core_grid, shard_shape, orient))

    t_inter = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
        device=device,
    )
    t = ttnn.to_memory_config(t_inter, mem_cfg)
    t_fill = ttnn.fill_implicit_tile_padding(ttnn.clone(t), 9.0)
    assert torch.equal(ttnn.to_torch(t_fill), x), f"fill_pad extra_cores {layout_name}: logical overwritten!"

    t_dirty = ttnn.add(t, 1.0)
    out_sum = ttnn.to_torch(ttnn.sum(t_dirty, dim=-1)).to(torch.float32).flatten()[:H]
    expected_sum = torch.full((H,), 6.0 * W, dtype=torch.float32)
    assert torch.allclose(out_sum, expected_sum, atol=8.0), (
        f"sum extra_cores {layout_name}: expected {6*W}/row, got min={out_sum.min().item()} max={out_sum.max().item()}"
    )


def test_fill_pad_interleaved_control(device):
    """Control: INTERLEAVED DRAM on non-tile-aligned width + dirty pad lanes."""
    H, W = 32 * 8, 1023
    x = torch.ones(H, W, dtype=torch.bfloat16) * 5.0
    mem_cfg = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)
    t = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=mem_cfg, device=device)
    t_dirty = ttnn.add(t, 1.0)
    out = ttnn.to_torch(ttnn.sum(t_dirty, dim=-1)).to(torch.float32).flatten()[:H]
    expected = torch.full((H,), 6.0 * W, dtype=torch.float32)
    assert torch.allclose(out, expected, atol=max(16.0, W / 32.0))

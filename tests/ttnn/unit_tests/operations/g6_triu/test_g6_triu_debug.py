# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""g6_triu knob coverage: the golden shapes all run one block per core (eff_depth 1). These turn the
Blocking Model knobs (block_tiles, cb_depth_blocks, min_tiles_per_core) so the multi-block,
double-buffered, ragged-last-block and fewer-core paths are exercised, bit-exact vs torch.triu."""

import pytest
import torch
import ttnn

from ttnn.operations.g6_triu import g6_triu, g6_triu_plan
from ttnn.operations.g6_triu import g6_triu_program_descriptor as pd


@pytest.mark.parametrize(
    "shape,diagonal,block_tiles,depth,min_tiles,assignment",
    [
        ((1, 1, 512, 512), 1, 1, 2, 1, "contiguous"),
        ((1, 1, 512, 512), 0, 2, 2, 8, "contiguous"),  # 32 cores x 8 tiles, 4 blocks of 2
        ((1, 1, 2048, 2048), 1, 8, 2, 1, "contiguous"),  # ragged: 38/37 tiles per core in blocks of 8
        ((1, 1, 2048, 2048), -40, 5, 1, 64, "contiguous"),  # single-buffer, 64 cores
        ((1, 1, 96, 320), 7, 3, 2, 4, "contiguous"),
        # Phase 0 cyclic path, kept live as a knob
        ((1, 1, 512, 512), 1, 1, 2, 1, "cyclic"),
        ((1, 1, 2048, 2048), 1, 8, 2, 1, "cyclic"),
        ((1, 1, 96, 320), 7, 3, 2, 4, "cyclic"),
    ],
)
def test_knobs(shape, diagonal, block_tiles, depth, min_tiles, assignment, device, monkeypatch):
    monkeypatch.setattr(pd, "CORE_ASSIGNMENT", assignment)
    monkeypatch.setattr(pd, "BLOCK_TILES_REQUEST", block_tiles)
    monkeypatch.setattr(pd, "CB_DEPTH_BLOCKS", depth)
    monkeypatch.setattr(pd, "MIN_TILES_PER_CORE", min_tiles)
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    x_dev = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    plan = g6_triu_plan(x_dev)
    assert plan.block_tiles == min(block_tiles, plan.core_tiles_max)
    out = ttnn.to_torch(g6_triu(x_dev, diagonal))
    assert torch.equal(out.view(torch.int16), torch.triu(x, diagonal).view(torch.int16))


# R2 cross-RISC knobs: reader zero/keep-write shares (of pd.SHARE_DEN) and edge-mask placement, on the
# multi-block, single-buffer, ragged and cyclic paths (the reader must flush its own writes before a slot is
# refilled), and on diagonals that put edge tiles at many deltas (two edge tiles per row when d % 32 != 0).
@pytest.mark.parametrize(
    "shape,diagonal,block_tiles,depth,min_tiles,assignment,rz,rnz,edge_mask",
    [
        ((1, 1, 512, 512), 1, 1, 2, 4, "contiguous", 0, 2, "split"),  # R2 defaults, 4 blocks of 1
        ((1, 1, 512, 512), 0, 2, 1, 8, "contiguous", 1, 3, "split"),  # single-buffer refill after own writes
        ((1, 1, 2048, 2048), 17, 8, 2, 1, "contiguous", 2, 2, "split"),  # ragged, two edge deltas per row
        ((1, 1, 2048, 2048), -40, 5, 2, 64, "cyclic", 4, 4, "owner"),  # reader writes everything
        ((1, 1, 96, 320), 7, 3, 2, 4, "cyclic", 0, 4, "split"),
        ((1, 1, 96, 320), -20, 3, 1, 2, "contiguous", 3, 1, "owner"),
        ((1, 1, 512, 512), 1, 2, 2, 8, "contiguous", 2, 0, "reader"),
    ],
)
def test_rebalance_knobs(
    shape, diagonal, block_tiles, depth, min_tiles, assignment, rz, rnz, edge_mask, device, monkeypatch
):
    monkeypatch.setattr(pd, "CORE_ASSIGNMENT", assignment)
    monkeypatch.setattr(pd, "BLOCK_TILES_REQUEST", block_tiles)
    monkeypatch.setattr(pd, "CB_DEPTH_BLOCKS", depth)
    monkeypatch.setattr(pd, "MIN_TILES_PER_CORE", min_tiles)
    monkeypatch.setattr(pd, "READER_ZERO_SHARE", rz)
    monkeypatch.setattr(pd, "READER_NZ_SHARE", rnz)
    monkeypatch.setattr(pd, "EDGE_MASK_RISC", edge_mask)
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    x_dev = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    plan = g6_triu_plan(x_dev)
    assert (plan.reader_zero_share, plan.reader_nz_share, plan.edge_mask) == (rz, rnz, edge_mask)
    out = ttnn.to_torch(g6_triu(x_dev, diagonal))
    assert torch.equal(out.view(torch.int16), torch.triu(x, diagonal).view(torch.int16))


# R3 bank-staggered walk: every core with walk_rot > 0 starts mid-list and wraps. Pin the wrap across
# block boundaries (ragged blocks, single-buffer refill), cyclic stride, and the reader/writer ownership
# counters walking the rotated order — all bit-exact against torch.
@pytest.mark.parametrize(
    "shape, diagonal, block_tiles, depth, min_tiles, assignment, rnz, edge_mask",
    [
        ((1, 1, 512, 512), 1, None, 2, 4, "contiguous", 2, "split"),  # c1 defaults
        ((1, 1, 2048, 2048), 17, 5, 2, 1, "contiguous", 2, "split"),  # wrap inside a ragged multi-block walk
        ((1, 1, 2048, 2048), -40, 3, 1, 1, "cyclic", 1, "owner"),  # cyclic stride + single-buffer refill
        ((1, 1, 96, 320), 7, 2, 2, 3, "contiguous", 3, "reader"),
    ],
)
def test_bank_stagger(shape, diagonal, block_tiles, depth, min_tiles, assignment, rnz, edge_mask, device, monkeypatch):
    monkeypatch.setattr(pd, "BANK_STAGGER", True)
    monkeypatch.setattr(pd, "CORE_ASSIGNMENT", assignment)
    monkeypatch.setattr(pd, "BLOCK_TILES_REQUEST", block_tiles)
    monkeypatch.setattr(pd, "CB_DEPTH_BLOCKS", depth)
    monkeypatch.setattr(pd, "MIN_TILES_PER_CORE", min_tiles)
    monkeypatch.setattr(pd, "READER_NZ_SHARE", rnz)
    monkeypatch.setattr(pd, "EDGE_MASK_RISC", edge_mask)
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    x_dev = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    plan = g6_triu_plan(x_dev)
    assert plan.dram_banks > 0
    assert any(rot for *_, rot in pd.core_assignment(plan)), "case must exercise a rotated walk"
    out = ttnn.to_torch(g6_triu(x_dev, diagonal))
    assert torch.equal(out.view(torch.int16), torch.triu(x, diagonal).view(torch.int16))

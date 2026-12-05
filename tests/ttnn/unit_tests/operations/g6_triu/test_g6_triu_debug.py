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

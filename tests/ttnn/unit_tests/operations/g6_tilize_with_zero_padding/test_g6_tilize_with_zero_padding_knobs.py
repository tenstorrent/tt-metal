# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Knob-generality check: every blocking knob turned off its Phase 0 value stays bit-exact,
including multi-image (folded leading dims) and ragged last row blocks."""

import pytest
import torch
import ttnn

from ttnn.operations.g6_tilize_with_zero_padding import g6_tilize_with_zero_padding
import ttnn.operations.g6_tilize_with_zero_padding.g6_tilize_with_zero_padding_program_descriptor as pd


def _ref(x):
    *lead, h, w = x.shape
    hp, wp = -(-h // 32) * 32, -(-w // 32) * 32
    out = torch.zeros(tuple(lead) + (hp, wp), dtype=x.dtype)
    out[..., :h, :w] = x
    return out


@pytest.mark.parametrize("shape", [(2, 3, 100, 256), (1, 1, 1000, 512), (1, 2, 33, 64)], ids=str)
@pytest.mark.parametrize(
    "knobs",
    [
        {},
        {"BLOCK_TILE_ROWS": 3},
        {"BLOCK_TILE_ROWS": 2, "FORCE_NUM_COL_BLOCKS": 1},
        {"FORCE_NUM_COL_BLOCKS": 2, "IN_DEPTH_BLOCKS": 1, "OUT_DEPTH_BLOCKS": 3},
        {"MIN_BLOCK_WIDTH_TILES": 1},
        # Refinement 1: pipeline grain (piece-major CB layout, per-piece trid retire) and bank stagger.
        {"SUB_BLOCKS": 2},
        {"SUB_BLOCKS": 4, "BLOCK_TILE_ROWS": 3, "READ_TRIDS": 2},
        {"SUB_BLOCKS": 8, "FORCE_NUM_COL_BLOCKS": 1, "READ_TRIDS": 1},
        {"STAGGER": False},
    ],
    ids=str,
)
def test_knobs(device, shape, knobs, monkeypatch):
    for k, v in knobs.items():
        monkeypatch.setattr(pd, k, v)
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.bfloat16)
    tt_in = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    got = ttnn.to_torch(g6_tilize_with_zero_padding(tt_in))
    assert torch.equal(got.view(torch.int16), _ref(x).view(torch.int16))

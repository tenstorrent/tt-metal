# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Overlap-lamp sweep: block_tile_rows cap on p1/p4 (run under --profile)."""

import pytest
import torch
import torch.nn.functional as F

import ttnn
import sys
from ttnn.operations.g6_embedding import g6_embedding

op_mod = sys.modules["ttnn.operations.g6_embedding.g6_embedding"]

QWEN_LARGE = (248320, 1280)


@pytest.mark.parametrize("cap", [None, 1, 2, 4])
@pytest.mark.parametrize("index_shape", [(16, 4096), (1, 3844), (16, 1024)], ids=["p1", "p4", "p3"])
def test_sweep(device, index_shape, cap, monkeypatch):
    monkeypatch.setattr(op_mod, "BLOCK_TILE_ROWS_CAP", cap)
    torch.manual_seed(0)
    weight = torch.randn(QWEN_LARGE, dtype=torch.bfloat16)
    idx = torch.randint(0, QWEN_LARGE[0], index_shape, dtype=torch.int32)
    tt_w = ttnn.from_torch(weight, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    tt_i = ttnn.from_torch(idx, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    out = g6_embedding(tt_i, tt_w, layout=ttnn.TILE_LAYOUT)
    got = ttnn.to_torch(out)
    want = F.embedding(idx.to(torch.int64), weight)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))

# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Perf cases (p1..p4 + decode) for g6_embedding; run under --profile for device kernel ns."""

import pytest
import torch
import torch.nn.functional as F

import ttnn
from ttnn.operations.g6_embedding import g6_embedding

QWEN_LARGE = (248320, 1280)


@pytest.mark.parametrize(
    "index_shape",
    [(16, 4096), (8, 4096), (16, 1024), (1, 3844), (1, 1), (1, 128)],
    ids=["p1", "p2", "p3", "p4", "1x1", "1x128"],
)
def test_perf_case(device, index_shape):
    torch.manual_seed(0)
    weight = torch.randn(QWEN_LARGE, dtype=torch.bfloat16)
    idx = torch.randint(0, QWEN_LARGE[0], index_shape, dtype=torch.int32)
    tt_w = ttnn.from_torch(weight, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    tt_i = ttnn.from_torch(idx, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    out = g6_embedding(tt_i, tt_w, layout=ttnn.TILE_LAYOUT)
    got = ttnn.to_torch(out)
    want = F.embedding(idx.to(torch.int64), weight)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))

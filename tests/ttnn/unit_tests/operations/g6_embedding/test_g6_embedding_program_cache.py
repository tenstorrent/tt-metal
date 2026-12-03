# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""BB-07: a repeat call reuses the cached program descriptor and patches only the buffer addresses."""

import sys

import torch
import torch.nn.functional as F

import ttnn
from ttnn.operations.g6_embedding import g6_embedding

op_mod = sys.modules["ttnn.operations.g6_embedding.g6_embedding"]


def test_descriptor_cache_hit_patches_addresses(device):
    weight_shape = (262144, 64)
    gen = torch.Generator().manual_seed(3)
    weight = torch.randn(weight_shape, generator=gen, dtype=torch.bfloat16)
    tt_w = ttnn.from_torch(weight, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    op_mod._descriptor_cache.clear()
    keep = []  # keep outputs alive so each call gets a fresh output address
    for i in range(3):
        index = torch.randint(0, weight_shape[0], (2, 128), generator=gen, dtype=torch.int32)
        tt_i = ttnn.from_torch(index, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        out = g6_embedding(tt_i, tt_w, layout=ttnn.TILE_LAYOUT)
        keep.append((tt_i, out))
        want = F.embedding(index.to(torch.int64), weight)
        assert torch.equal(ttnn.to_torch(out).view(torch.int16), want.view(torch.int16))
        assert len(op_mod._descriptor_cache) == 1
    assert len({o.buffer_address() for _, o in keep}) == 3

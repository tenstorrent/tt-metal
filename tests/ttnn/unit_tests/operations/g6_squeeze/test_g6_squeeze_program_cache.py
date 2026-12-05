# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""BB-07: the program description is built once per call signature.

Repeat calls reuse the cached descriptors and only rewrite the buffer addresses, so a
repeat call with a fresh input/output (new addresses) must stay bit-exact, interleaved
shapes must not collide, and the descriptor cache must hold one entry per signature.
Production shapes only (BB-22).
"""

import torch
import ttnn

from ttnn.operations.g6_squeeze import g6_squeeze
from ttnn.operations.g6_squeeze import g6_squeeze_program_descriptor as pd

TILE = ttnn.TILE_LAYOUT
RM = ttnn.ROW_MAJOR_LAYOUT

CASES = [
    ((1, 1, 32, 2560), 0, TILE),  # c18
    ((1, 32, 2560), 0, TILE),  # c19 (same pages as c18, different rank)
    ((1, 1, 66, 128, 32), 0, RM),  # c6
    ((1, 1, 131072), 1, RM),  # c17
]


def test_g6_squeeze_program_cache_reuse(device):
    pd._DESCRIPTOR_CACHE.clear()
    keep = []
    for it in range(3):
        for shape, dim, layout in CASES:
            torch.manual_seed(it * 10 + len(shape))
            x = ttnn.from_torch(
                torch.randn(shape, dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=layout,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            held = ttnn.to_torch(x)
            out = g6_squeeze(x, dim)
            keep.append((x, out))  # keep buffers alive so every call gets fresh addresses
            got = ttnn.to_torch(out)
            assert torch.equal(got.view(torch.int16), torch.squeeze(held, dim).contiguous().view(torch.int16))
    # c18 and c19 have the same padded page geometry only up to rank: distinct keys.
    assert len(pd._DESCRIPTOR_CACHE) == len(CASES)

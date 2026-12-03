# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 4 A/B bench vs stock ttnn.expand (run with `scripts/run_safe_pytest.sh --profile --no-py-zones`).

Per case: 2 g6_expand calls then 2 ttnn.expand calls on the same input (each result checked equal);
the ops_perf_results CSV then holds, per case, two g6 rows (GenericOp) followed by stock's rows.
"""

import pytest
import torch
import ttnn

from ttnn.operations.g6_expand import g6_expand

CASES = [
    # production (regime R1)
    ((1, 1, 1, 512), [1, 1, 512, 512], ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ((1, 1, 1, 256), [1, 1, 256, 256], ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ((1, 1, 1, 196), [1, 1, 196, 196], ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ((1, 1, 1, 185), [1, 1, 185, 185], ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ((1, 1, 1, 207), [1, 1, 207, 207], ttnn.bfloat16, ttnn.TILE_LAYOUT),
    # regime RG
    ((32, 1), [32, 32], ttnn.float32, ttnn.TILE_LAYOUT),
    ((32, 1), [32, 32], ttnn.float32, ttnn.ROW_MAJOR_LAYOUT),
    ((2, 1, 4), [3, 2, -1, 3, -1], ttnn.int32, ttnn.TILE_LAYOUT),
    ((2, 1, 4), [3, 2, -1, 3, -1], ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
    ((1, 1, 1, 512), [1, 1, 512, 512], ttnn.float32, ttnn.TILE_LAYOUT),
    ((1, 1, 1, 512), [1, 1, 512, 512], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
    ((1, 1, 512, 1), [1, 1, 512, 512], ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ((1, 1, 512, 1), [1, 1, 512, 512], ttnn.float32, ttnn.ROW_MAJOR_LAYOUT),
    ((1, 1, 1, 256), [8, 1, 256, 256], ttnn.bfloat16, ttnn.TILE_LAYOUT),
    ((1, 64, 128), [16, 64, 128], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
]


@pytest.mark.parametrize("shape, sizes, dtype, layout", CASES)
def test_g6_expand_ab_stock(device, shape, sizes, dtype, layout):
    torch.manual_seed(0)
    t = torch.randn(shape)
    if dtype == ttnn.int32:
        t = torch.randint(-1000, 1000, shape, dtype=torch.int32)
    x = ttnn.from_torch(t, dtype=dtype, layout=layout, device=device)
    outs = [g6_expand(x, sizes) for _ in range(2)]
    refs = [ttnn.expand(x, sizes) for _ in range(2)]
    ttnn.synchronize_device(device)
    assert torch.equal(ttnn.to_torch(outs[-1]), ttnn.to_torch(refs[-1]))

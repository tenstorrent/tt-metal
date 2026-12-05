# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Perf probe cases for g6_squeeze (run under scripts/run_safe_pytest.sh --profile).

Production cases only (BB-22): c1 (perf focus), c6 (flagged RM), c18 (tiny), c17
(one huge row), c22 (largest TILE), c28 (largest case). Asserts bit-exactness too.
"""

import os

import pytest
import torch
import ttnn

from ttnn.operations.g6_squeeze import g6_squeeze

TILE = ttnn.TILE_LAYOUT
RM = ttnn.ROW_MAJOR_LAYOUT

CASES = {
    "c1": ((1, 1, 2048, 3072), 0, TILE),
    "c6": ((1, 1, 66, 128, 32), 0, RM),
    "c18": ((1, 1, 32, 2560), 0, TILE),
    "c17": ((1, 1, 131072), 1, RM),
    "c22": ((1, 1, 8448, 3072), 0, TILE),
    "c28": ((1, 1, 1026, 2048, 128), 0, RM),
}
_SELECT = os.environ.get("G6_PERF_CASES")
_IDS = _SELECT.split(",") if _SELECT else list(CASES)


@pytest.mark.parametrize("case", _IDS)
def test_g6_squeeze_perf(device, case):
    shape, dim, layout = CASES[case]
    torch.manual_seed(0)
    torch_x = torch.randn(shape, dtype=torch.bfloat16)
    x = ttnn.from_torch(
        torch_x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    held = ttnn.to_torch(x)
    out = g6_squeeze(x, dim)
    got = ttnn.to_torch(out)
    assert torch.equal(got.view(torch.int16), torch.squeeze(held, dim).contiguous().view(torch.int16))

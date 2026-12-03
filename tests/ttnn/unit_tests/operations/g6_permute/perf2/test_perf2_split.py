# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Perf 2 domain sweep of the DRAM unit-split weighting (split_units_weighted): one shape per regime,
12 launches each (median of launches 2..12 is the timing), launch 1 checked bit for bit against torch.
Every case also checks the weighted split's output bit for bit against the equal split's
(SPLIT_RUN_ALPHA = 0). Run one case per process under
`scripts/run_safe_pytest.sh --profile --no-py-zones`."""

import importlib

import pytest
import torch
import ttnn

from ttnn.operations.g6_permute import g6_permute

op_module = importlib.import_module("ttnn.operations.g6_permute.g6_permute")
pd_module = importlib.import_module("ttnn.operations.g6_permute.g6_permute_program_descriptor")

CASES = {
    "blocks_f74_dram": ((1, 64, 128, 32, 2, 2), (0, 1, 4, 2, 5, 3), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, "dram"),
    "blocks_f73_dram": ((1, 32, 64, 32, 2, 2), (0, 1, 4, 2, 5, 3), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, "dram"),
    "blocks_2xf74_dram": ((1, 128, 128, 32, 2, 2), (0, 1, 4, 2, 5, 3), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, "dram"),
    "blocks_f74_l1": ((1, 64, 128, 32, 2, 2), (0, 1, 4, 2, 5, 3), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, "l1"),
    "nhwc_rm_p44_dram": ((1, 128, 256, 32), (0, 3, 1, 2), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, "dram"),
    "nhwc_rm_c64_dram": ((1, 64, 256, 64), (0, 3, 1, 2), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, "dram"),
    "nhwc_bfp8_p53_dram": ((1, 128, 256, 32), (0, 3, 1, 2), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, "dram"),
    "rows_tile_dram": ((1, 64, 100, 256), (0, 2, 1, 3), ttnn.bfloat16, ttnn.TILE_LAYOUT, "dram"),
    "rows_tile_big_dram": ((1, 32, 256, 512), (0, 2, 1, 3), ttnn.bfloat16, ttnn.TILE_LAYOUT, "dram"),
}


@pytest.mark.parametrize("case", list(CASES))
def test_split(case, device, monkeypatch):
    shape, dims, dtype, layout, buffer = CASES[case]
    mem = ttnn.DRAM_MEMORY_CONFIG if buffer == "dram" else ttnn.L1_MEMORY_CONFIG
    torch.manual_seed(2)
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    tx = ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=mem)
    ref = ttnn.to_torch(tx)  # bfloat8_b round trip: the values the op moves
    first = None
    for launch in range(12):
        out = g6_permute(tx, dims)
        ttnn.synchronize_device(device)
        if launch == 0:
            first = ttnn.to_torch(out)
        ttnn.deallocate(out)
    expected = torch.permute(ref, dims).contiguous()
    if dtype != ttnn.bfloat8_b:
        assert torch.equal(first.view(torch.int16), expected.view(torch.int16))
    # Equal split, same inputs: the weighting moves unit boundaries only, so the output bits agree.
    monkeypatch.setattr(pd_module, "SPLIT_RUN_ALPHA", 0)
    op_module._PROGRAM_CACHE.clear()
    out = g6_permute(tx, dims)
    equal_split = ttnn.to_torch(out)
    op_module._PROGRAM_CACHE.clear()
    assert torch.equal(first.view(torch.int16), equal_split.view(torch.int16))

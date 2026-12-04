# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 2 lever sweep (run under --profile): write bank stagger, split placement (row_wise),
row_cb_depth x block_tile_rows cap. One CSV row per case in parametrization order; every
result is checked bit for bit."""

import functools
import sys

import pytest
import torch
import torch.nn.functional as F

import ttnn
from ttnn.operations.g6_embedding import g6_embedding

op_mod = sys.modules["ttnn.operations.g6_embedding.g6_embedding"]

QWEN_LARGE = (248320, 1280)

# (WRITE_BANK_STAGGER, SPLIT_ROW_WISE, ROW_CB_DEPTH, BLOCK_TILE_ROWS_CAP)
VARIANTS = {
    "base": (False, True, 2, None),
    "stagger": (True, True, 2, None),
    "stagger_colwise": (True, False, 2, None),
    "stagger_d3": (True, True, 3, None),
    "stagger_d3_c3": (True, True, 3, 3),
    "stagger_d4_c2": (True, True, 4, 2),
    "base_d3": (False, True, 3, None),
}


@functools.lru_cache(maxsize=1)
def _host_table():
    return torch.randn(QWEN_LARGE, generator=torch.Generator().manual_seed(42), dtype=torch.bfloat16)


_tables = {}


def _device_table(device):
    if id(device) not in _tables:
        _tables[id(device)] = ttnn.from_torch(
            _host_table(), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
        )
    return _tables[id(device)]


@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("index_shape", [(16, 4096), (16, 1024)], ids=["p1", "p3"])
def test_lever(device, index_shape, variant, monkeypatch):
    stagger, row_wise, depth, cap = VARIANTS[variant]
    monkeypatch.setattr(op_mod, "WRITE_BANK_STAGGER", stagger)
    monkeypatch.setattr(op_mod, "SPLIT_ROW_WISE", row_wise)
    monkeypatch.setattr(op_mod, "ROW_CB_DEPTH", depth)
    monkeypatch.setattr(op_mod, "BLOCK_TILE_ROWS_CAP", cap)
    torch.manual_seed(0)
    idx = torch.randint(0, QWEN_LARGE[0], index_shape, dtype=torch.int32)
    tt_i = ttnn.from_torch(idx, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    got = ttnn.to_torch(g6_embedding(tt_i, _device_table(device), layout=ttnn.TILE_LAYOUT))
    want = F.embedding(idx.to(torch.int64), _host_table())
    assert torch.equal(got.contiguous().view(torch.int16), want.contiguous().view(torch.int16))

# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 3: reader transaction-id sliding window (READ_TRID_DEPTH) x ROW_CB_DEPTH x
BLOCK_TILE_ROWS_CAP. test_trid_perf gives one --profile CSV row per case in parametrization
order; test_trid_paths pins bit-exactness of the trid path on every kernel path (partial
tile-rows / padding, short last block, R1b width split, TILE index, single block)."""

import functools
import sys

import pytest
import torch
import torch.nn.functional as F

import ttnn
from ttnn.operations.g6_embedding import g6_embedding

op_mod = sys.modules["ttnn.operations.g6_embedding.g6_embedding"]

QWEN_LARGE = (248320, 1280)
QWEN_SMALL = (262144, 64)
FLUX_LARGE = (131072, 2560)

# (READ_TRID_DEPTH, ROW_CB_DEPTH, BLOCK_TILE_ROWS_CAP)
VARIANTS = {
    "base": (0, 2, None),
    "t1": (1, 2, None),
    "t2": (2, 2, None),
    "t3_d3": (3, 3, None),
    "t4_d4": (4, 4, None),
    "t4_d4_c3": (4, 4, 3),
    "t6_d6_c2": (6, 6, 2),
}


@functools.lru_cache(maxsize=4)
def _host_table(shape):
    return torch.randn(shape, generator=torch.Generator().manual_seed(42), dtype=torch.bfloat16)


_tables = {}


def _device_table(device, shape):
    key = (id(device), shape)
    if key not in _tables:
        for old in list(_tables):
            ttnn.deallocate(_tables.pop(old))
        _tables[key] = ttnn.from_torch(
            _host_table(shape), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
        )
    return _tables[key]


def _run(device, index_shape, weight_shape, monkeypatch, variant, index_layout=ttnn.ROW_MAJOR_LAYOUT):
    trid, depth, cap = VARIANTS[variant]
    monkeypatch.setattr(op_mod, "READ_TRID_DEPTH", trid)
    monkeypatch.setattr(op_mod, "ROW_CB_DEPTH", depth)
    monkeypatch.setattr(op_mod, "BLOCK_TILE_ROWS_CAP", cap)
    torch.manual_seed(0)
    idx = torch.randint(0, weight_shape[0], index_shape, dtype=torch.int32)
    tt_i = ttnn.from_torch(idx, dtype=ttnn.uint32, layout=index_layout, device=device)
    got = ttnn.to_torch(g6_embedding(tt_i, _device_table(device, weight_shape), layout=ttnn.TILE_LAYOUT))
    want = F.embedding(idx.to(torch.int64), _host_table(weight_shape))
    assert torch.equal(got.contiguous().view(torch.int16), want.contiguous().view(torch.int16))


@pytest.mark.parametrize("variant", list(VARIANTS))
@pytest.mark.parametrize("index_shape", [(16, 4096), (16, 1024)], ids=["p1", "p3"])
def test_trid_perf(device, index_shape, variant, monkeypatch):
    _run(device, index_shape, QWEN_LARGE, monkeypatch, variant)


PATHS = [
    pytest.param((3, 77), QWEN_LARGE, ttnn.ROW_MAJOR_LAYOUT, id="partial_rows_qwen1280"),
    pytest.param((1, 3844), QWEN_LARGE, ttnn.ROW_MAJOR_LAYOUT, id="p4_1x3844"),
    pytest.param((16, 4096), QWEN_SMALL, ttnn.ROW_MAJOR_LAYOUT, id="16x4096_qwen64"),
    pytest.param((1, 512), FLUX_LARGE, ttnn.ROW_MAJOR_LAYOUT, id="1x512_flux2560_R1b"),
    pytest.param((1, 1), QWEN_LARGE, ttnn.ROW_MAJOR_LAYOUT, id="1x1_single_block"),
    pytest.param((40, 77), QWEN_SMALL, ttnn.TILE_LAYOUT, id="tile_index_40x77"),
    pytest.param((5, 1000), FLUX_LARGE, ttnn.ROW_MAJOR_LAYOUT, id="partial_rows_flux2560"),
]


@pytest.mark.parametrize("variant", ["t2", "t4_d4", "t6_d6_c2"])
@pytest.mark.parametrize("index_shape, weight_shape, index_layout", PATHS)
def test_trid_paths(device, index_shape, weight_shape, index_layout, variant, monkeypatch):
    _run(device, index_shape, weight_shape, monkeypatch, variant, index_layout)

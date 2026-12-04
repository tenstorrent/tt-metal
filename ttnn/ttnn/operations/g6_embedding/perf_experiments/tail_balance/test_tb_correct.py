# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""tail_balance: bit-exact correctness of the dyn / static claim kernels against torch."""

import importlib
import os
import sys
from pathlib import Path

import pytest
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tb_descriptor  # noqa: E402

OP = importlib.import_module("ttnn.operations.g6_embedding.g6_embedding")

SHAPES = [
    # (index_shape, table_rows, D, index_layout)
    ((16, 4096), 262144, 64, "RM"),
    ((1, 4096), 248320, 1280, "RM"),
    ((3, 77), 262144, 64, "RM"),
    ((5, 1000), 4096, 2560, "RM"),
    ((1, 1), 262144, 64, "RM"),
    ((1, 33), 4096, 1280, "RM"),
    ((40, 77), 262144, 64, "TILE"),
    ((1, 256), 4096, 2560, "TILE"),
    ((1,), 4096, 2560, "TILE"),
]


@pytest.mark.parametrize("variant", ["dyn", "static"])
@pytest.mark.parametrize("g", ["auto", "1", "3"])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: f"{'x'.join(map(str, s[0]))}_D{s[2]}_{s[3]}")
def test_bit_exact(shape, g, variant, device, monkeypatch):
    import torch  # local: no global torch import under ttnn/

    index_shape, rows, D, lay = shape
    if g == "auto":
        monkeypatch.delenv("TB_G", raising=False)
    else:
        monkeypatch.setenv("TB_G", g)
    tb_descriptor.install(OP, variant, monkeypatch)
    torch.manual_seed(0)
    table = torch.randn(rows, D, dtype=torch.bfloat16)
    idx = torch.randint(0, rows, index_shape, dtype=torch.int64)
    w = ttnn.from_torch(table, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    layout = ttnn.TILE_LAYOUT if lay == "TILE" else ttnn.ROW_MAJOR_LAYOUT
    i = ttnn.from_torch(idx.to(torch.int32), dtype=ttnn.uint32, layout=layout, device=device)
    for _ in range(2):  # second launch exercises the descriptor-cache hit and the counter reset
        out = OP.g6_embedding(i, w)
        got = ttnn.to_torch(out).reshape(*index_shape, D)
        ref = torch.nn.functional.embedding(idx, table)
        assert torch.equal(got.view(torch.int16), ref.view(torch.int16))

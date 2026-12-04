# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""A/B form for Refinement 7 (run under run_safe_pytest.sh --profile): the production bf16 ROW_MAJOR -> TILE
forms with H or W not a multiple of 32, whose tile padding row_major_to_tile now writes (stock's zeros).
Per case, in one profiler session: g6 with the padding unwritten (TO_TILE_PADDING_UNWRITTEN = True, the
form before Refinement 7), g6 as shipped (zero padding), stock ttnn.to_layout. The CSV's rows come in
that order. Without --profile it is a correctness check of the shipped form against stock, padding included."""

import sys

import pytest
import torch

import ttnn
from ttnn.operations.g6_to_layout import g6_to_layout

import ttnn.operations.g6_to_layout.g6_to_layout_program_descriptor as pd

op_mod = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout"]

CASES = [
    ("c270", (1, 1, 1, 512)),
    ("c289", (1, 1, 1, 256)),
    ("c291", (1, 1, 1, 196)),
    ("c310", (1, 1, 1, 185)),
    ("c312", (1, 1, 1, 207)),
    ("c1989", (16, 1, 1536)),
    ("c1991", (16, 1, 512)),
    ("c2022", (8, 1, 1536)),
    ("c2024", (8, 1, 512)),
]


def _run(tt_x, unwritten):
    previous = pd.TO_TILE_PADDING_UNWRITTEN
    pd.TO_TILE_PADDING_UNWRITTEN = unwritten
    op_mod._PROGRAM_CACHE.clear()
    try:
        return g6_to_layout(tt_x, ttnn.TILE_LAYOUT)
    finally:
        pd.TO_TILE_PADDING_UNWRITTEN = previous
        op_mod._PROGRAM_CACHE.clear()


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_ab_ragged_row_major_to_tile(device, case):
    _, shape = case
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.bfloat16)
    tt_x = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    before = _run(tt_x, True)
    after = _run(tt_x, False)
    stock = ttnn.to_layout(tt_x, ttnn.TILE_LAYOUT)
    ttnn.synchronize_device(device)
    assert torch.equal(ttnn.to_torch(before).view(torch.int16), x.view(torch.int16))
    padded = lambda t: ttnn.from_device(t).to_torch_with_padded_shape().view(torch.int16)
    assert torch.equal(padded(after), padded(stock))

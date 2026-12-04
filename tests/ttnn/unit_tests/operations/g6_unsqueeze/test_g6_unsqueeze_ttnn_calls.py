# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 5: every call ttnn's own unit tests make to ttnn.unsqueeze, answered by g6_unsqueeze itself.

The call forms are those of tests/ttnn/unit_tests/base_functionality/test_unsqueeze.py (ttnn_unit_test_refusals.md
lists the 6 the op refused before: 4 bfloat16 relayouts, 2 out-of-range dims). Each is run through g6_unsqueeze and
ttnn.unsqueeze on the same input: same shape, padded shape, dtype, layout, memory config, and the same bits — the
tile padding included (native zeroes it). The module has no native fallback, so nothing here can pass by running
ttnn.unsqueeze inside the op.
"""

import pytest
import torch
import ttnn

import ttnn.operations.g6_unsqueeze.g6_unsqueeze as g6_module
import ttnn.operations.g6_unsqueeze.g6_unsqueeze_program_descriptor as g6_pd
from ttnn.operations.g6_unsqueeze import g6_unsqueeze

BF16, F32 = ttnn.bfloat16, ttnn.float32
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT

# test_unsqueeze's parametrization, verbatim (bfloat16, DRAM interleaved: from_torch's defaults).
TTNN_CALLS = [
    ((1, 1, 253), 2, RM),
    ((1, 1, 253), -2, RM),
    ((1, 253), 1, RM),
    ((1, 1, 253), -2, TILE),
    ((1, 253), 1, TILE),
    ((57, 83), 1, TILE),
    ((123, 259), -2, TILE),
    ((57, 83), 1, RM),
    ((123, 259), -2, RM),
    ((8732,), 1, RM),
    ((8732,), -1, RM),
    ((8732,), 0, RM),
]

# The same two paths beyond ttnn's calls: float32, L1, rank 3/4 leading dims, multi-block per RISC.
EXTRA_CALLS = [
    ((57, 83), 1, TILE, F32, "dram"),
    ((2, 3, 40, 70), 2, TILE, BF16, "dram"),
    ((2, 3, 40, 70), -2, TILE, F32, "l1"),
    ((123, 259), -2, TILE, BF16, "l1"),
    ((8732,), 1, RM, F32, "dram"),
    ((3, 5, 77), 3, RM, BF16, "dram"),
    ((2, 3, 33), -1, RM, F32, "l1"),
]


def _bits(t):
    return t.contiguous().view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


def _assert_matches_native(out, ref):
    assert tuple(out.shape) == tuple(ref.shape)
    assert tuple(out.padded_shape) == tuple(ref.padded_shape)
    assert out.dtype == ref.dtype and out.layout == ref.layout
    assert out.memory_config() == ref.memory_config()
    got, want = out.cpu().to_torch_with_padded_shape(), ref.cpu().to_torch_with_padded_shape()
    assert torch.equal(_bits(got), _bits(want)), "values (padding included) differ from ttnn.unsqueeze"


def _run(device, shape, dim, layout, dtype=BF16, buffer="dram", poison=None):
    torch.manual_seed(0)
    x = torch.rand(shape, dtype=torch.bfloat16 if dtype == BF16 else torch.float32)
    mc = ttnn.L1_MEMORY_CONFIG if buffer == "l1" else ttnn.DRAM_MEMORY_CONFIG
    tt_x = ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=mc)
    if poison is not None:
        tt_x = ttnn.fill_implicit_tile_padding(tt_x, poison)
    out = g6_unsqueeze(tt_x, dim)
    ref = ttnn.unsqueeze(tt_x, dim)
    _assert_matches_native(out, ref)
    assert torch.equal(_bits(ttnn.to_torch(out)), _bits(torch.unsqueeze(x, dim)))
    return tt_x, out


def test_no_native_fallback():
    assert not hasattr(g6_module, "NATIVE_FALLBACK")
    assert not hasattr(g6_module, "FALLBACK_CALLS")


@pytest.mark.parametrize(
    "shape,dim,layout", TTNN_CALLS, ids=[f"{list(c[0])}-d{c[1]}-{c[2]}".replace(" ", "") for c in TTNN_CALLS]
)
def test_ttnn_call(device, shape, dim, layout):
    _run(device, shape, dim, layout)


@pytest.mark.parametrize("shape,dim", [((1, 1, 253), 4), ((1, 1, 253), -5)], ids=["dim4", "dim-5"])
def test_ttnn_invalid_call(device, expect_error, shape, dim):
    x = torch.rand(shape, dtype=torch.bfloat16)
    tt_x = ttnn.from_torch(x, layout=RM, device=device)
    with expect_error(RuntimeError, r"Dimension out of range"):
        g6_unsqueeze(tt_x, dim)


@pytest.mark.parametrize(
    "shape,dim,layout,dtype,buffer",
    EXTRA_CALLS,
    ids=[f"{list(c[0])}-d{c[1]}-{c[2]}-{c[3]}-{c[4]}".replace(" ", "") for c in EXTRA_CALLS],
)
def test_relayout_extra(device, shape, dim, layout, dtype, buffer):
    _run(device, shape, dim, layout, dtype, buffer)


def test_row_split_poisoned_padding(device):
    """Input tile padding = 7: the output's padding (columns >= W of row 0, rows 1..31) stays zero as native's."""
    _run(device, (57, 83), 1, TILE, poison=7.0)


@pytest.mark.parametrize(
    "shape,dim,layout",
    [((123, 259), 1, TILE), ((8732,), 1, RM), ((3, 5, 77), 3, RM)],
    ids=["row_split", "scatter", "scatter_rows"],
)
@pytest.mark.parametrize("depth", [1, 2])
def test_relayout_streaming(device, monkeypatch, shape, dim, layout, depth):
    """Pinned small blocks: several blocks per RISC, both buffer depths, ragged last block."""
    monkeypatch.setattr(g6_pd, "RELAYOUT_MAX_BLOCK_UNITS", 3 if layout == TILE else 7)
    monkeypatch.setattr(g6_pd, "RELAYOUT_BUFFER_DEPTH", depth)
    monkeypatch.setattr(g6_pd, "MAX_CORES", 4)
    _run(device, shape, dim, layout)

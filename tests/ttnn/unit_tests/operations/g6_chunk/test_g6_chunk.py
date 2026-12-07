# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for g6_chunk (immutable spec; the implementer must not edit it).

g6_chunk(x, chunks, dim=0) == torch.chunk(x, chunks, dim), every piece a new
DRAM-interleaved TILE tensor holding the input values bit for bit.

BB-22: only the contract's three cases (c1, c2, c3) and cases the spec's rules
require are exercised -- no shape sweep. The contract cases stand in for the
usual single-tile / multi-tile / non-square / multi-batch shapes.

Grading: helpers.TOLERANCES is ("exact", None) -> bit equality (torch.equal on
the int16 view of the bfloat16 values; NaN payloads included).
"""

import pytest
import torch
import ttnn

from ttnn.operations.g6_chunk import g6_chunk

C1 = (1, 1, 512, 18432)
C2 = (1, 1, 2048, 18432)
C3 = (1, 1, 32, 2560)


def pytorch_g6_chunk(x, chunks, dim=0):
    return [p.clone() for p in torch.chunk(x, chunks, dim)]


def _make_input(shape, device):
    torch.manual_seed(42)
    torch_x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    tt_x = ttnn.from_torch(
        torch_x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    return torch_x, tt_x


def _bits(t):
    return t.contiguous().view(torch.int16)


def _check(out, expected, tt_x, *, check_buffers=True):
    assert isinstance(out, list), f"expected a list, got {type(out).__name__}"
    assert len(out) == len(expected), f"piece count {len(out)} != {len(expected)}"
    for k, (piece, ref) in enumerate(zip(out, expected)):
        assert piece.dtype == tt_x.dtype, f"piece {k} dtype {piece.dtype}"
        assert piece.layout == tt_x.layout, f"piece {k} layout {piece.layout}"
        assert piece.memory_config() == tt_x.memory_config(), f"piece {k} memory_config {piece.memory_config()}"
        got = ttnn.to_torch(piece)
        assert list(got.shape) == list(ref.shape), f"piece {k} shape {list(got.shape)} != {list(ref.shape)}"
        got = got.to(torch.bfloat16)
        assert torch.equal(
            _bits(got), _bits(ref)
        ), f"piece {k}: {int((_bits(got) != _bits(ref)).sum())} of {ref.numel()} elements differ (bit-exact)"
    if check_buffers and len(out) > 1:
        addrs = [p.buffer_address() for p in out]
        assert len(set(addrs)) == len(addrs), f"pieces share a buffer: {addrs}"
        assert tt_x.buffer_address() not in addrs, "a piece is a view of x's buffer"


# --- the contract's cases (chunks 2, dim -1) -------------------------------


@pytest.mark.parametrize("shape", [C3, C1, C2], ids=["c3_1x1x32x2560", "c1_1x1x512x18432", "c2_1x1x2048x18432"])
def test_g6_chunk_contract_cases(device, shape):
    torch_x, tt_x = _make_input(shape, device)
    expected = pytorch_g6_chunk(torch_x, 2, dim=-1)
    out = g6_chunk(tt_x, 2, dim=-1)
    _check(out, expected, tt_x)


# --- rule 5: the map derives from d and the whole shape (dim -2 on c1's shape: S = 256 rows)


def test_g6_chunk_dim_minus2(device):
    torch_x, tt_x = _make_input(C1, device)
    expected = pytorch_g6_chunk(torch_x, 2, dim=-2)
    out = g6_chunk(tt_x, 2, dim=-2)
    _check(out, expected, tt_x)


# --- BB-07: program-cache replay with a different chunks on the same shape


def test_g6_chunk_cache_replay(device):
    torch_x, tt_x = _make_input(C3, device)
    first = g6_chunk(tt_x, 2, dim=-1)
    _check(first, pytorch_g6_chunk(torch_x, 2, dim=-1), tt_x)
    four = g6_chunk(tt_x, 4, dim=-1)  # 4 pieces of 640 columns
    _check(four, pytorch_g6_chunk(torch_x, 4, dim=-1), tt_x)
    again = g6_chunk(tt_x, 2, dim=-1)
    _check(again, pytorch_g6_chunk(torch_x, 2, dim=-1), tt_x)
    _check(first, pytorch_g6_chunk(torch_x, 2, dim=-1), tt_x)


# --- BB-06: repeat determinism


def test_g6_chunk_repeat(device):
    torch_x, tt_x = _make_input(C2, device)
    a = g6_chunk(tt_x, 2, dim=-1)
    b = g6_chunk(tt_x, 2, dim=-1)
    expected = pytorch_g6_chunk(torch_x, 2, dim=-1)
    _check(a, expected, tt_x)
    _check(b, expected, tt_x)


# --- rule 2: P = 1 returns input_tensor itself


def test_g6_chunk_one_piece(device):
    torch_x, tt_x = _make_input(C3, device)
    out = g6_chunk(tt_x, 1, dim=-1)
    assert isinstance(out, list) and len(out) == 1
    assert out[0] is tt_x, "P = 1 must return input_tensor itself"
    _check(out, pytorch_g6_chunk(torch_x, 1, dim=-1), tt_x, check_buffers=False)


# --- validation (host-side, no program)


# Refinement 2: dim = -5 (= -(rank + 1)) moved out of this list — ttnn.chunk answers it (with
# views of x), so g6_chunk must too (test_g6_chunk_dim_minus_rank_minus1). dim = -6 still fails.
@pytest.mark.parametrize(
    "chunks, dim",
    [(0, -1), (-2, -1), (2.0, -1), (2, 4), (2, -6)],
    ids=["chunks0", "chunks_neg", "chunks_float", "dim4", "dim_minus6"],
)
def test_g6_chunk_invalid_args(device, expect_error, chunks, dim):
    _, tt_x = _make_input(C3, device)
    with expect_error((ValueError, RuntimeError), ""):
        g6_chunk(tt_x, chunks, dim=dim)


def test_g6_chunk_dim_minus_rank_minus1(device):
    # Refinement 2: like ttnn.chunk, dim = -(rank + 1) returns views of x itself, as many as the
    # chunks of the last dim (2560 in 2 -> 2), and launches no program.
    _, tt_x = _make_input(C3, device)
    out = g6_chunk(tt_x, 2, dim=-5)
    assert len(out) == 2 and all(p is tt_x for p in out)


def test_g6_chunk_non_aligned(device):
    # Refinement 2 (was test_g6_chunk_refuses_non_aligned): dim -2 of 32 rows in 2 -> S = 16, a
    # cut inside a tile ("h_non_aligned"). ttnn.chunk answers it, so g6_chunk answers it too:
    # two (1, 1, 16, 2560) pieces (padded to 32 rows), bit-exact.
    torch_x, tt_x = _make_input(C3, device)
    out = g6_chunk(tt_x, 2, dim=-2)
    _check(out, pytorch_g6_chunk(torch_x, 2, dim=-2), tt_x)

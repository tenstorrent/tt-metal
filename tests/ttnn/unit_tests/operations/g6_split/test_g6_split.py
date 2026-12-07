# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for g6_split (immutable spec for the implementer).

g6_split(x, split_size, dim=0) == torch.split(x, split_size, dim) with an int
split_size, returned as a list of K NEW device tensors, every value bit-exact.
Grading is bit equality (helpers.TOLERANCES = ("exact", None)).

Cases: the production call (and its dim=-1 / K=1 forms), plus small tile-aligned
shapes that exercise the general page mapping of Phase 0 (outer > 1, dim 2 with
a shorter last piece, dims 0 and 1, the default dim, a single tile). Host-only
validation checks need no device work.
"""

import pytest
import torch

import ttnn
from ttnn.operations.g6_split import g6_split


def pytorch_g6_split(x, split_size, dim=0):
    return [piece.clone() for piece in torch.split(x, split_size, dim)]


def _to_device(x, device, memory_config=None):
    return ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG,
    )


def _bits(t):
    return t.contiguous().view(torch.int16)


def _check(out, expected, x_tt):
    assert isinstance(out, list), f"expected a list, got {type(out).__name__}"
    assert len(out) == len(expected), f"piece count {len(out)} != {len(expected)}"
    x_mc = x_tt.memory_config()
    for k, (piece, ref) in enumerate(zip(out, expected)):
        assert piece.dtype == ttnn.bfloat16, f"piece {k} dtype {piece.dtype}"
        assert piece.layout == ttnn.TILE_LAYOUT, f"piece {k} layout {piece.layout}"
        assert piece.memory_config() == x_mc, f"piece {k} memory_config {piece.memory_config()}"
        got = ttnn.to_torch(piece)
        assert list(got.shape) == list(ref.shape), f"piece {k} shape {list(got.shape)} != {list(ref.shape)}"
        assert torch.equal(_bits(got.to(torch.bfloat16)), _bits(ref)), f"piece {k} values differ (bit-exact gate)"
    addresses = [piece.buffer_address() for piece in out]
    assert len(set(addresses)) == len(addresses), f"pieces share a buffer: {addresses}"
    assert x_tt.buffer_address() not in addresses, "a piece shares the buffer of x"


def _call(x_tt, split_size, dim, dim_mode):
    if dim_mode == "kw":
        return g6_split(x_tt, split_size, dim=dim)
    if dim_mode == "pos":
        return g6_split(x_tt, split_size, dim)
    assert dim == 0
    return g6_split(x_tt, split_size)  # default dim


CASES = [
    # (shape, split_size, dim, dim_mode)
    pytest.param((1, 1, 32, 248320), 62080, 3, "kw", id="prod-d3"),
    pytest.param((1, 1, 32, 248320), 62080, -1, "kw", id="prod-dneg1"),
    pytest.param((1, 1, 32, 248320), 62080, 3, "pos", id="prod-d3-positional"),
    pytest.param((1, 1, 32, 248320), 248320, 3, "kw", id="prod-K1"),
    pytest.param((1, 1, 32, 32), 32, 3, "kw", id="single-tile-K1"),
    pytest.param((1, 1, 64, 256), 64, 3, "kw", id="multi-tile-row-d3"),
    pytest.param((1, 2, 128, 64), 96, 2, "kw", id="nonsquare-d2-short-last"),
    pytest.param((3, 2, 64, 64), 2, 0, "kw", id="multi-batch-d0-short-last"),
    pytest.param((2, 3, 32, 64), 2, -3, "kw", id="d1-negative"),
    pytest.param((2, 1, 32, 32), 1, 0, "default", id="default-dim"),
]


@pytest.mark.parametrize("shape,split_size,dim,dim_mode", CASES)
def test_g6_split(device, shape, split_size, dim, dim_mode):
    torch.manual_seed(42)
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    expected = pytorch_g6_split(x, split_size, dim)
    x_tt = _to_device(x, device)
    out = _call(x_tt, split_size, dim, dim_mode)
    _check(out, expected, x_tt)


def test_g6_split_special_values(device):
    """NaN payloads, +-inf, -0.0, denormals survive bit for bit in every piece."""
    torch.manual_seed(42)
    shape, split_size, dim = (1, 1, 32, 248320), 62080, 3
    x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    bits = _bits(x).clone()
    specials = [0x7FC0, 0x7FC5, 0xFFC0, 0x7F80, 0xFF80, 0x8000, 0x0001, 0x7F7F, 0xFF7F]
    for start in range(0, shape[3], split_size):
        for j, pattern in enumerate(specials):
            bits[0, 0, j % 32, start + (j * 37) % split_size] = pattern - 0x10000 if pattern >= 0x8000 else pattern
    x = bits.view(torch.bfloat16)
    expected = pytorch_g6_split(x, split_size, dim)
    x_tt = _to_device(x, device)
    assert torch.equal(_bits(ttnn.to_torch(x_tt).to(torch.bfloat16)), _bits(x)), "precondition: device input bits"
    _check(g6_split(x_tt, split_size, dim=dim), expected, x_tt)


def test_g6_split_repeat_new_tensors(device):
    """Cache hits read this call's x and write this call's pieces (rule 7, BB-06, BB-07)."""
    torch.manual_seed(42)
    shape, split_size, dim = (1, 1, 32, 248320), 62080, 3
    x1 = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    x1_tt = _to_device(x1, device)
    exp1 = pytorch_g6_split(x1, split_size, dim)
    out1 = g6_split(x1_tt, split_size, dim=dim)
    _check(out1, exp1, x1_tt)

    out1b = g6_split(x1_tt, split_size, dim=dim)  # same inputs: bit-identical
    _check(out1b, exp1, x1_tt)

    x2 = (torch.randn(shape, dtype=torch.float32) * 4.0).to(torch.bfloat16)
    x2_tt = _to_device(x2, device)
    exp2 = pytorch_g6_split(x2, split_size, dim)
    out2 = g6_split(x2_tt, split_size, dim=dim)
    _check(out2, exp2, x2_tt)
    _check(out1, exp1, x1_tt)  # earlier pieces untouched

    # Same shape, different split_size (K = 1): must not replay the K = 4 program.
    out_one = g6_split(x2_tt, shape[3], dim=dim)
    _check(out_one, pytorch_g6_split(x2, shape[3], dim), x2_tt)

    # Pieces own their storage: free x and piece 0, overwrite, re-check the rest.
    ttnn.deallocate(x1_tt)
    ttnn.deallocate(out1[0])
    scratch = _to_device(torch.full(shape, 3.0, dtype=torch.bfloat16), device)
    for k in range(1, len(out1)):
        assert torch.equal(_bits(ttnn.to_torch(out1[k]).to(torch.bfloat16)), _bits(exp1[k])), f"piece {k} changed"
    ttnn.deallocate(scratch)


# --- host-side validation (no device program runs) -----------------------------


@pytest.mark.parametrize(
    "split_size,dim,error",
    [
        pytest.param(0, 3, RuntimeError, id="split_size-0"),
        pytest.param(-32, 3, RuntimeError, id="split_size-negative"),
        pytest.param(32.0, 3, TypeError, id="split_size-float"),
        pytest.param([32, 16], 3, RuntimeError, id="split_size-list-not-covering"),
        pytest.param(32, 4, RuntimeError, id="dim-4"),
        pytest.param(32, -5, RuntimeError, id="dim-minus5"),
    ],
)
def test_g6_split_rejects_bad_args(device, expect_error, split_size, dim, error):
    """The error forms of ttnn.split raise the same exception kind (Refinement 2)."""
    x_tt = _to_device(torch.zeros((1, 1, 32, 64), dtype=torch.bfloat16), device)
    with expect_error(error, ""):
        g6_split(x_tt, split_size, dim=dim)


def test_g6_split_rejects_host_tensor(expect_error):
    x = ttnn.from_torch(torch.zeros((1, 1, 32, 64), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    with expect_error((ValueError, RuntimeError), ""):
        g6_split(x, 32, dim=3)


# --- forms Phase 0 refused, answered since Refinement 2 ---------------------------


def _check_values(out, expected):
    assert len(out) == len(expected)
    for k, (piece, ref) in enumerate(zip(out, expected)):
        got = ttnn.to_torch(piece).to(torch.bfloat16)
        assert list(got.shape) == list(ref.shape), f"piece {k} shape {list(got.shape)} != {list(ref.shape)}"
        assert torch.equal(_bits(got), _bits(ref)), f"piece {k} values differ"


def test_g6_split_rank3(device):
    x = torch.randn((1, 32, 64), dtype=torch.float32).to(torch.bfloat16)
    _check_values(g6_split(_to_device(x, device), 32, dim=2), pytorch_g6_split(x, 32, 2))


def test_g6_split_l1_input(device):
    x = torch.randn((1, 1, 32, 64), dtype=torch.float32).to(torch.bfloat16)
    x_tt = _to_device(x, device, ttnn.L1_MEMORY_CONFIG)
    out = g6_split(x_tt, 32, dim=3)
    assert all(p.memory_config() == ttnn.L1_MEMORY_CONFIG for p in out)
    _check_values(out, pytorch_g6_split(x, 32, 3))


def test_g6_split_list_split_size(device):
    x = torch.randn((1, 1, 32, 96), dtype=torch.float32).to(torch.bfloat16)
    _check_values(g6_split(_to_device(x, device), [32, 64], dim=3), pytorch_g6_split(x, [32, 64], 3))


def test_g6_split_non_tile_aligned_cut(device):
    x = torch.randn((1, 1, 32, 64), dtype=torch.float32).to(torch.bfloat16)
    _check_values(g6_split(_to_device(x, device), 16, dim=3), pytorch_g6_split(x, 16, 3))

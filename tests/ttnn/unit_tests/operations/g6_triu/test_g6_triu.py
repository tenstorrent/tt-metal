# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for g6_triu (immutable spec for the implementer).

g6_triu(x, diagonal) == torch.triu(x, diagonal), bit for bit: kept values are
copies of the input bits and zeroed values are +0.0 (0x0000). The golden
tolerance entry is ("exact", None), so every check compares the int16 bit
patterns. Shapes stay inside the contract (BB-22): the four contract cases
plus the cases the spec's rules require (non-square input, diagonals off the
tile grid, extreme diagonals, cache alternation, special values, validation).
The contract's input is always (1, 1, H, W): a multi-batch input is refused by
validation, so batch coverage is the rank / leading-dim validation case.
"""

import pytest
import torch
import ttnn

from ttnn.operations.g6_triu import g6_triu


def _to_device(x, device, memory_config=None):
    return ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG,
        preserve_nan_values=True,
    )


def _reference(x, diagonal):
    return torch.triu(x, diagonal)


def _assert_bits_equal(actual, expected, what):
    assert actual.dtype == expected.dtype, f"{what}: dtype {actual.dtype} != {expected.dtype}"
    assert list(actual.shape) == list(expected.shape), f"{what}: shape {list(actual.shape)} != {list(expected.shape)}"
    a = actual.contiguous().view(torch.int16)
    e = expected.contiguous().view(torch.int16)
    diff = a != e
    if bool(diff.any()):
        first = tuple(int(i) for i in diff.nonzero()[0])
        raise AssertionError(
            f"{what}: {int(diff.sum())} of {diff.numel()} elements differ; first at {first}: "
            f"got 0x{int(a[first]) & 0xFFFF:04X} expected 0x{int(e[first]) & 0xFFFF:04X}"
        )


def _check(out, x, x_dev, diagonal, what):
    assert isinstance(out, ttnn.Tensor), f"{what}: not a ttnn.Tensor"
    assert out.dtype == ttnn.bfloat16, f"{what}: dtype {out.dtype}"
    assert out.layout == ttnn.TILE_LAYOUT, f"{what}: layout {out.layout}"
    mc = out.memory_config()
    assert (
        mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED and mc.buffer_type == ttnn.BufferType.DRAM
    ), f"{what}: memory_config {mc}"
    assert out.buffer_address() != x_dev.buffer_address(), f"{what}: output aliases the input"
    _assert_bits_equal(ttnn.to_torch(out), _reference(x, diagonal), what)
    _assert_bits_equal(ttnn.to_torch(x_dev), x, f"{what}: input unchanged")


def _randn(shape, seed=42):
    torch.manual_seed(seed)
    return torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)


def _with_special_values(x):
    """Every eighth element (keep, zero and edge tiles alike) gets NaN, -inf, +inf, -0.0 or the subnormal 0x0001."""
    patterns = torch.tensor([0x7FC0, -128, 0x7F80, -32768, 0x0001], dtype=torch.int16)  # -128 = 0xFF80, -32768 = 0x8000
    flat = x.view(torch.int16).clone().reshape(-1)
    pos = torch.arange(0, flat.numel(), 8)
    flat[pos] = patterns[torch.arange(pos.numel()) % patterns.numel()]
    return flat.reshape(x.shape).view(torch.bfloat16)


# Contract cases c1..c4 (single tile, multi-tile, largest) plus rule-6 cases
# (non-square input, diagonals that cut tiles at arbitrary offsets).
@pytest.mark.parametrize(
    "shape,diagonal",
    [
        ((1, 1, 512, 512), 1),  # c1, causal mask, perf focus
        ((1, 1, 2048, 2048), 1),  # c2, largest
        ((1, 1, 32, 32), 0),  # c3, single tile
        ((1, 1, 512, 512), 0),  # c4, main diagonal kept
        ((1, 1, 64, 128), 3),  # non-square (rule 6)
        ((1, 1, 128, 64), -5),  # non-square, tall (rule 6)
        ((1, 1, 512, 512), 45),  # diagonal off the tile grid (rule 6)
        ((1, 1, 512, 512), -37),  # negative diagonal (rule 6)
    ],
    ids=["c1-512-d1", "c2-2048-d1", "c3-32-d0", "c4-512-d0", "64x128-d3", "128x64-dm5", "512-d45", "512-dm37"],
)
def test_g6_triu(shape, diagonal, device):
    x = _randn(shape)
    x_dev = _to_device(x, device)
    out = g6_triu(x_dev, diagonal)
    _check(out, x, x_dev, diagonal, f"{shape} diagonal {diagonal}")


@pytest.mark.parametrize("diagonal", [1, 0], ids=["d1", "d0"])
def test_g6_triu_special_values(diagonal, device):
    """Rule 1: NaN, +-inf, -0.0 and denormals are copied bit for bit where kept and become +0.0 where zeroed."""
    shape = (1, 1, 512, 512)
    x = _with_special_values(_randn(shape))
    x_dev = _to_device(x, device)
    _assert_bits_equal(ttnn.to_torch(x_dev), x, "host round trip of the special-value input")
    out = g6_triu(x_dev, diagonal)
    _check(out, x, x_dev, diagonal, f"special values diagonal {diagonal}")


def test_g6_triu_causal_mask_of_neg_inf(device):
    """Rule 1: triu(full(-inf), 1) is -inf strictly above the diagonal and +0.0 elsewhere, no NaN."""
    shape = (1, 1, 512, 512)
    x = torch.full(shape, float("-inf"), dtype=torch.bfloat16)
    x_dev = _to_device(x, device)
    out = g6_triu(x_dev, 1)
    _check(out, x, x_dev, 1, "full(-inf) diagonal 1")
    assert not bool(torch.isnan(ttnn.to_torch(out).float()).any())


def test_g6_triu_diagonal_cache_alternation(device):
    """Rule 3: same shape, diagonal 1 / 0 / 1 in one process; each call returns its own mask."""
    shape = (1, 1, 512, 512)
    x = _randn(shape)
    x_dev = _to_device(x, device)
    x2 = _randn(shape, seed=43)
    x2_dev = _to_device(x2, device)
    for k, (inp, inp_dev, d) in enumerate([(x, x_dev, 1), (x, x_dev, 0), (x2, x2_dev, 1)]):
        out = g6_triu(inp_dev, d)
        _check(out, inp, inp_dev, d, f"call {k} diagonal {d}")


@pytest.mark.parametrize(
    "diagonal",
    [2**40, -(2**40), 32, -31, 2**31, -(2**31) - 1],
    ids=["2p40", "m2p40", "32", "m31", "2p31", "m2p31m1"],
)
def test_g6_triu_diagonal_extremes(diagonal, device):
    """Rules 4 and 5: diagonals beyond [-H, W] give all zeros or a copy, in a new tensor."""
    shape = (1, 1, 32, 32)
    x = _randn(shape)
    x_dev = _to_device(x, device)
    out = g6_triu(x_dev, diagonal)
    _check(out, x, x_dev, diagonal, f"diagonal {diagonal}")


@pytest.mark.parametrize("case", ["diagonal_bool", "diagonal_float", "rank5", "batch2", "l1", "h_not_tile"])
def test_g6_triu_validation(case, device, expect_error):
    """Spec Validation: malformed calls raise ValueError or RuntimeError."""
    if case == "rank5":
        args = (_to_device(_randn((1, 1, 1, 32, 32)), device), 0)
    elif case == "batch2":
        args = (_to_device(_randn((2, 1, 32, 32)), device), 0)
    elif case == "l1":
        args = (_to_device(_randn((1, 1, 32, 32)), device, memory_config=ttnn.L1_MEMORY_CONFIG), 0)
    elif case == "h_not_tile":
        args = (_to_device(_randn((1, 1, 48, 32)), device), 0)
    else:
        x_dev = _to_device(_randn((1, 1, 32, 32)), device)
        args = (x_dev, True if case == "diagonal_bool" else 1.0)
    with expect_error((ValueError, RuntimeError), ""):
        g6_triu(*args)

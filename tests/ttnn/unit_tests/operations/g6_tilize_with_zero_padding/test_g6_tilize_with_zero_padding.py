# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for g6_tilize_with_zero_padding (immutable spec — do not modify).

The op is graded BIT-EXACT (spec "## Precision"): the whole output, padding
included, is compared as int16 bit patterns. The PCC / relative-RMS tolerances
of eval/metrics.py do not apply (exact-copy op). Shapes are the contract's three
cases (BB-22); the special-value, negative-zero and stale-buffer cases are the
ones the spec's rules require.
"""

import pytest
import torch
import ttnn

from ttnn.operations.g6_tilize_with_zero_padding import g6_tilize_with_zero_padding

SHAPES = [
    (1, 1, 1000, 512),  # c1: 32 x 16 output tiles, 8 live rows in the last tile row
    (1, 1, 100, 256),  # c2: 4 x 8 tiles, 4 live rows
    (1, 1, 33, 64),  # c3: 2 x 2 tiles, 1 live row
]

SPECIAL_BITS = [
    0x0000,
    0x8000,
    0x7F80,
    0xFF80,
    0x7FC1,
    0x7F81,
    0xFF81,
    0x0001,
    0x8001,
    0x007F,
    0x7F7F,
    0x3F80,
]


def _padded(e):
    return -(-e // 32) * 32


def pytorch_reference(x):
    *lead, h, w = x.shape
    out = torch.zeros(tuple(lead) + (_padded(h), _padded(w)), dtype=x.dtype)
    out[..., :h, :w] = x
    return out


def _bits(t):
    return t.contiguous().view(torch.int16)


def _make_input(shape, fill):
    torch.manual_seed(42)
    if fill == "randn":
        return torch.randn(shape, dtype=torch.bfloat16)
    if fill == "special_bits":
        pats = torch.tensor([b - 0x10000 if b >= 0x8000 else b for b in SPECIAL_BITS], dtype=torch.int16)
        idx = torch.randint(0, len(pats), shape)
        return pats[idx].view(torch.bfloat16)
    if fill == "negative_zero":
        return torch.full(shape, -0.0, dtype=torch.bfloat16)
    raise ValueError(fill)


def _run_and_check(device, x):
    tt_in = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    tt_out = g6_tilize_with_zero_padding(tt_in)
    expected = pytorch_reference(x)

    assert tt_out.layout == ttnn.TILE_LAYOUT
    assert tt_out.dtype == ttnn.bfloat16
    assert tt_out.memory_config().buffer_type == ttnn.BufferType.DRAM
    assert tt_out.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    assert tuple(tt_out.shape) == tuple(expected.shape)

    got = ttnn.to_torch(tt_out)
    assert tuple(got.shape) == tuple(expected.shape)
    mismatches = int((_bits(got) != _bits(expected)).sum())
    assert mismatches == 0, f"{mismatches} bit mismatches (padding rows H..Hp-1 must be 0x0000)"


@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_randn(device, shape):
    _run_and_check(device, _make_input(shape, "randn"))


@pytest.mark.parametrize("fill", ["special_bits", "negative_zero"])
@pytest.mark.parametrize("shape", [(1, 1, 33, 64), (1, 1, 100, 256)], ids=lambda s: "x".join(map(str, s)))
def test_bit_patterns(device, shape, fill):
    _run_and_check(device, _make_input(shape, fill))


@pytest.mark.parametrize("shape", [(1, 1, 33, 64), (1, 1, 1000, 512)], ids=lambda s: "x".join(map(str, s)))
def test_stale_buffers(device, shape):
    """L1 and the output's future DRAM address hold non-zero data before the call."""
    x = _make_input(shape, "randn")
    out_shape = (shape[0], shape[1], _padded(shape[2]), _padded(shape[3]))
    stale_dram = ttnn.from_torch(
        torch.ones(out_shape, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    stale_l1 = ttnn.from_torch(
        torch.ones((1, 1, 256, 1024), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    ttnn.deallocate(stale_dram)
    ttnn.deallocate(stale_l1)
    _run_and_check(device, x)


def test_repeat_is_deterministic(device):
    x = _make_input((1, 1, 100, 256), "randn")
    tt_in = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    a = _bits(ttnn.to_torch(g6_tilize_with_zero_padding(tt_in)))
    b = _bits(ttnn.to_torch(g6_tilize_with_zero_padding(tt_in)))
    assert torch.equal(a, b)


# Refinement 3 (answers every ttnn.tilize_with_zero_padding call): rank != 4 and L1 inputs, refused
# up to Refinement 2, are accepted now. These two tests pin the accepted results (stock semantics:
# rank-3 keeps its logical shape; the output follows the input's memory config).
def test_rank3_accepted(device):
    x = torch.randn((1, 33, 64), dtype=torch.bfloat16)
    tt_in = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    tt_out = g6_tilize_with_zero_padding(tt_in)
    assert tuple(tt_out.shape) == (1, 33, 64) and tuple(tt_out.padded_shape) == (1, 64, 64)
    got = tt_out.cpu().to_torch_with_padded_shape()
    assert torch.equal(_bits(got), _bits(pytorch_reference(x)))


def test_l1_accepted(device):
    x = torch.randn((1, 1, 33, 64), dtype=torch.bfloat16)
    tt_in = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    tt_out = g6_tilize_with_zero_padding(tt_in)
    assert tt_out.memory_config().buffer_type == ttnn.BufferType.L1
    assert torch.equal(_bits(ttnn.to_torch(tt_out)), _bits(pytorch_reference(x)))


def test_validation_rejects_host_tensor(expect_error):
    x = torch.randn((1, 1, 33, 64), dtype=torch.bfloat16)
    tt_in = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    with expect_error((ValueError, RuntimeError), ""):
        g6_tilize_with_zero_padding(tt_in)

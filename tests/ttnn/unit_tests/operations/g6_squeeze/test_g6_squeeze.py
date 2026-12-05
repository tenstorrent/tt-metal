# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for g6_squeeze (immutable spec for the implementer).

g6_squeeze moves no value: the output's logical values must equal the input's
bit for bit (the op's helpers.TOLERANCES entry is ("exact", None)), so every
comparison here is on raw bits, never PCC. Shapes are production cases of the
spec (BB-22), the small ones of each class.
"""

import pytest
import torch
import ttnn

from ttnn.operations.g6_squeeze import g6_squeeze

TILE = ttnn.TILE_LAYOUT
RM = ttnn.ROW_MAJOR_LAYOUT


def pytorch_g6_squeeze(x: torch.Tensor, dim: int) -> torch.Tensor:
    return torch.squeeze(x, dim)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


def _to_device(torch_x, layout, device, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(torch_x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=memory_config)


def _check(out, x, torch_ref_input, dim, layout):
    expected = pytorch_g6_squeeze(torch_ref_input, dim)
    assert tuple(out.shape) == tuple(expected.shape)
    assert tuple(out.padded_shape) == tuple(expected.shape)  # no production case has tile padding
    assert out.dtype == ttnn.bfloat16
    assert out.layout == layout
    assert out.memory_config() == x.memory_config()
    got = ttnn.to_torch(out)
    assert got.dtype == torch.bfloat16
    assert torch.equal(_bits(got), _bits(expected)), "output is not bit-identical to torch.squeeze"


CASES = [
    # (shape, dim, layout)
    ((1, 1, 32, 2560), 0, TILE),  # c18: single tile row
    ((1, 32, 2560), 0, TILE),  # c19: rank 3 -> 2
    ((1, 1, 256, 3072), 0, TILE),  # c2: multi-tile, non-square
    ((1, 1, 2048, 3072), 0, TILE),  # c1: perf focus, 6144 tiles
    ((1, 1, 66, 128, 32), 0, RM),  # c6: 64 B rows, rank 5 -> 4
    ((1, 1, 66, 128, 256), 0, RM),  # c7: 512 B rows
    ((1, 1, 131072), 1, RM),  # c17: one 262144 B row, dim 1
]


@pytest.mark.parametrize(
    "shape, dim, layout",
    CASES,
    ids=[f"{'x'.join(map(str, s))}-d{d}-{'tile' if l == TILE else 'rm'}" for s, d, l in CASES],
)
def test_g6_squeeze(device, shape, dim, layout):
    torch.manual_seed(42)
    torch_x = torch.randn(shape, dtype=torch.bfloat16)
    x = _to_device(torch_x, layout, device)
    out = g6_squeeze(x, dim)
    # Reference on the bits the device actually holds.
    _check(out, x, ttnn.to_torch(x), dim, layout)


def test_g6_squeeze_negative_dim(device):
    torch.manual_seed(42)
    shape = (1, 1, 2048, 3072)
    torch_x = torch.randn(shape, dtype=torch.bfloat16)
    x = _to_device(torch_x, TILE, device)
    out = g6_squeeze(x, -4)
    assert tuple(out.shape) == (1, 2048, 3072)
    _check(out, x, ttnn.to_torch(x), 0, TILE)


def test_g6_squeeze_keyword_dim(device):
    torch.manual_seed(42)
    torch_x = torch.randn((1, 32, 2560), dtype=torch.bfloat16)
    x = _to_device(torch_x, TILE, device)
    out = g6_squeeze(x, dim=0)
    _check(out, x, ttnn.to_torch(x), 0, TILE)


def _special_values(shape):
    specials = torch.tensor(
        [0x7FC1, 0x7F80, 0xFF80, 0x8000, 0x0000, 0x0001, 0x8001, 0x0040, 0x7F7F, 0xFF7F, 0x3F80, 0xBF80],
        dtype=torch.int32,
    ).to(torch.int16)
    n = 1
    for s in shape:
        n *= s
    reps = (n + specials.numel() - 1) // specials.numel()
    return specials.repeat(reps)[:n].reshape(shape).view(torch.bfloat16)


@pytest.mark.parametrize(
    "shape, dim, layout",
    [((1, 1, 32, 2560), 0, TILE), ((1, 1, 66, 128, 32), 0, RM)],
    ids=["tile", "rm"],
)
def test_g6_squeeze_special_values_bit_exact(device, shape, dim, layout):
    torch_x = _special_values(shape)
    x = _to_device(torch_x, layout, device)
    held = ttnn.to_torch(x)  # the bits the device input holds (NaN payloads, denormals, -0.0)
    out = g6_squeeze(x, dim)
    _check(out, x, held, dim, layout)


def test_g6_squeeze_input_unchanged(device):
    torch.manual_seed(42)
    shape = (1, 1, 256, 3072)
    x = _to_device(torch.randn(shape, dtype=torch.bfloat16), TILE, device)
    before = _bits(ttnn.to_torch(x)).clone()
    out = g6_squeeze(x, 0)
    _check(out, x, ttnn.to_torch(x), 0, TILE)
    assert tuple(x.shape) == shape
    assert torch.equal(_bits(ttnn.to_torch(x)), before)


def test_g6_squeeze_refusals(device, expect_error):
    def _expect_refusal(fn):
        # Any message: the spec names only the exception types.
        with expect_error((ValueError, RuntimeError), ""):
            fn()

    torch.manual_seed(42)
    x = _to_device(torch.randn((1, 1, 32, 2560), dtype=torch.bfloat16), TILE, device)
    _expect_refusal(lambda: g6_squeeze(x, 2))  # size 32, not 1
    _expect_refusal(lambda: g6_squeeze(x, 4))  # out of range
    _expect_refusal(lambda: g6_squeeze(x, -5))  # out of range
    _expect_refusal(lambda: g6_squeeze(x, 0.0))  # not an int

    x2 = _to_device(torch.randn((1, 2560), dtype=torch.bfloat16), RM, device)
    _expect_refusal(lambda: g6_squeeze(x2, 0))  # rank 2

    x_rm = _to_device(torch.randn((2, 4, 1), dtype=torch.bfloat16), RM, device)
    _expect_refusal(lambda: g6_squeeze(x_rm, 2))  # drops the last dim: storage condition fails

    x_l1 = _to_device(torch.randn((1, 1, 32, 64), dtype=torch.bfloat16), TILE, device, ttnn.L1_MEMORY_CONFIG)
    _expect_refusal(lambda: g6_squeeze(x_l1, 0))  # not DRAM interleaved

    x_host = ttnn.from_torch(torch.randn((1, 1, 32, 64), dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=TILE)
    _expect_refusal(lambda: g6_squeeze(x_host, 0))  # not on device

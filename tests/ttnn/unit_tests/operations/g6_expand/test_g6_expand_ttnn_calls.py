# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 4: g6_expand answers every call ttnn's own unit tests make to ttnn.expand
(tests/ttnn/unit_tests/base_functionality/test_expand.py; refusal list ttnn_unit_test_refusals.md:
45 float32 + 42 int32 calls), each compared with ttnn.expand on the same input: values (bit-exact),
shape, padded shape, dtype, layout, memory config, and view-ness (same buffer iff stock returns one).
"""

import math

import pytest
import torch
import ttnn

from ttnn.operations.g6_expand import g6_expand

SHAPES_SAME_RANK = [
    [(4, 1), (4, 2)],
    [(1, 32), (32, -1)],
    [(1, 32), (64, 32)],
    [(8, 1), (8, 8)],
    [(8, 1), (-1, 32)],
    [(32, 1), (32, 32)],  # test_expand_callback
]
SHAPES_RANK_INCREASE = [
    [(3, 1), (2, 3, 1)],
    [(3, 1), (2, -1, 4)],
    [(1, 4), (3, 2, -1)],
    [(2, 1), (4, 3, 2, 5)],
    [(1, 1), (2, 3, 4, 5)],
    [(1,), (2, 3, 4)],
    [(4,), (2, 3, -1)],
    [(1, 3, 1), (2, -1, -1, 4)],
    [(1, 1, 1), (5, 4, 3, 2)],
    [(2, 1, 4), (3, 2, -1, 3, -1)],
    [(3, 1), (0, 3, 1)],
    [(3, 1), (2, 3, 0)],
    [(3, 1), (1, 3, 1)],
    [(3, 1), (1, 1, 3, 1)],
]
# Beyond ttnn's own calls: the other byte widths, larger and multi-tile shapes, L1, non-production bf16.
SHAPES_EXTRA = [
    [(1, 1, 1, 96), (2, 3, 70, 96)],
    [(5, 1, 40), (5, 33, 40)],
    [(2, 70, 1), (2, 70, 65)],
    [(1, 1, 1, 256), (2, 1, 256, 256)],
]


def _torch_input(torch_dtype, shape):
    torch.manual_seed(2024)
    if torch_dtype == torch.int32:
        return torch.randint(-(2**31), 2**31, shape, dtype=torch.int32)
    return torch.randn(shape).to(torch_dtype)


def _bits(t):
    t = t.contiguous()
    return t.view(torch.int16) if t.element_size() == 2 else t.view(torch.int32)


def _compare(x, sizes):
    ref = ttnn.expand(x, sizes)
    out = g6_expand(x, sizes)
    assert list(out.shape) == list(ref.shape)
    assert list(out.padded_shape) == list(ref.padded_shape)
    assert out.dtype == ref.dtype
    assert out.layout == ref.layout
    assert out.memory_config() == ref.memory_config()
    if math.prod(ref.shape):
        same_ref = ref.buffer_address() == x.buffer_address()
        same_out = out.buffer_address() == x.buffer_address()
        assert same_out == same_ref, f"view-ness differs: stock {same_ref}, g6 {same_out}"
    got, want = ttnn.to_torch(out), ttnn.to_torch(ref)
    assert got.shape == want.shape
    assert torch.equal(_bits(got), _bits(want))


@pytest.mark.parametrize("input_shape, sizes", SHAPES_SAME_RANK + SHAPES_RANK_INCREASE)
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
@pytest.mark.parametrize("torch_dtype", [torch.float32, torch.int32])
def test_ttnn_expand_calls(device, input_shape, sizes, layout, torch_dtype):
    # ttnn's tests build x with from_torch and no dtype: float32 / int32 (bfloat16 values in float32).
    x = ttnn.from_torch(_torch_input(torch_dtype, input_shape), layout=layout, device=device)
    _compare(x, sizes)


@pytest.mark.parametrize("input_shape, sizes", SHAPES_SAME_RANK[:3] + SHAPES_RANK_INCREASE[:10] + SHAPES_EXTRA)
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.uint16, ttnn.uint32])
def test_other_dtypes(device, input_shape, sizes, layout, dtype):
    torch_dtype = {ttnn.bfloat16: torch.bfloat16, ttnn.uint16: torch.int16, ttnn.uint32: torch.int32}[dtype]
    t = (
        _torch_input(torch.float32, input_shape).to(torch_dtype)
        if dtype == ttnn.bfloat16
        else (torch.randint(0, 30000, input_shape, dtype=torch_dtype))
    )
    x = ttnn.from_torch(t, dtype=dtype, layout=layout, device=device)
    _compare(x, sizes)


@pytest.mark.parametrize("input_shape, sizes", SHAPES_EXTRA)
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
def test_l1_float32(device, input_shape, sizes, layout):
    x = ttnn.from_torch(
        _torch_input(torch.float32, input_shape), layout=layout, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    _compare(x, sizes)


@pytest.mark.parametrize(
    "input_shape, sizes, error_msg",
    [
        [(3, 1), (-1, 3, 1), "Leading dimension must be non-negative"],
        [(3, 1), (2, 4, 1), "Only size 1 dimensions can be expanded"],
        [(3, 1), (2, 3, -2), "Expand dimension size must be -1"],
    ],
)
def test_invalid(device, input_shape, sizes, error_msg, expect_error):
    x = ttnn.from_torch(torch.rand(input_shape).bfloat16().float(), layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    with expect_error(RuntimeError, error_msg):
        g6_expand(x, sizes)


@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
@pytest.mark.parametrize("torch_dtype", [torch.float32, torch.int32])
def test_program_cache(device, layout, torch_dtype):
    """As ttnn's test_expand_callback: a second identical call adds no program-cache entry."""
    for i in range(2):
        x = ttnn.from_torch(_torch_input(torch_dtype, (32, 1)), layout=layout, device=device)
        before = device.num_program_cache_entries()
        out = g6_expand(x, [32, 32])
        added = device.num_program_cache_entries() - before
        if i == 0:
            assert added > 0 or before > 0
        else:
            assert added == 0
        assert torch.equal(_bits(ttnn.to_torch(out)), _bits(ttnn.to_torch(x).expand(32, 32)))

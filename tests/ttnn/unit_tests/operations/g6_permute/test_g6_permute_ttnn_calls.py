# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Refinement 7: g6_permute answers every call form of ttnn's own permute tests (ttnn_unit_test_refusals.md).

Each case runs the call form of a ttnn unit test (shape, dtype, layout, memory config, dims, keyword
arguments) through g6_permute and through ttnn.permute on the same input, and requires the same
output: logical values bit for bit, shape, padded shape, dtype, layout, memory config, and the tile
padding where pad_value makes it observable. The refusal reasons of the list are grouped below.
"""

from __future__ import annotations

import itertools

import pytest
import torch
import ttnn

from ttnn.operations.g6_permute import g6_permute


def _random(dtype, shape, seed=2005):
    torch.manual_seed(seed)
    if dtype == ttnn.int32:
        return torch.randint(-(2**31), 2**31, shape, dtype=torch.int32)
    if dtype in (ttnn.uint32,):
        return torch.randint(0, 2**31, shape, dtype=torch.int32)
    if dtype == ttnn.uint16:
        return torch.randint(0, 2**16, shape, dtype=torch.int32).to(torch.uint16)
    if dtype == ttnn.uint8:
        return torch.randint(0, 2**8, shape, dtype=torch.int32).to(torch.uint8)
    if dtype == ttnn.float32:
        return torch.rand(shape, dtype=torch.float32)
    if dtype == ttnn.bfloat8_b:
        magnitude = 1 + torch.rand(shape)  # one exponent per block: exact through any re-blocking
        return torch.where(torch.rand(shape) < 0.5, -magnitude, magnitude)
    return torch.rand(shape, dtype=torch.bfloat16)


def _bits(t):
    if t.dtype in (torch.bfloat16,):
        return t.view(torch.int16)
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    return t


def _same_values(a, b):
    assert list(a.shape) == list(b.shape), f"shape {list(a.shape)} != {list(b.shape)}"
    assert torch.equal(_bits(a), _bits(b)), f"{(_bits(a) != _bits(b)).sum().item()} values differ"


def _run(
    device,
    shape,
    dims,
    dtype,
    layout,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
    out_memory_config=None,
    pad_value=None,
    torch_input=None,
):
    torch_input = _random(dtype, shape) if torch_input is None else torch_input
    x = ttnn.from_torch(torch_input, dtype=dtype, layout=layout, device=device, memory_config=memory_config)
    kwargs = {}
    if out_memory_config is not None:
        kwargs["memory_config"] = out_memory_config
    if pad_value is not None:
        kwargs["pad_value"] = pad_value
    expected = ttnn.permute(x, dims, **kwargs)
    actual = g6_permute(x, dims, **kwargs)

    assert list(actual.shape) == list(expected.shape)
    assert list(actual.padded_shape) == list(expected.padded_shape)
    assert actual.dtype == expected.dtype
    assert actual.layout == expected.layout
    assert actual.memory_config() == expected.memory_config(), f"{actual.memory_config()} != {expected.memory_config()}"
    _same_values(ttnn.to_torch(actual), ttnn.to_torch(expected))
    if dtype != ttnn.bfloat8_b:
        # The values are also torch.permute's (bfloat16 compared through ttnn's own readback).
        _same_values(ttnn.to_torch(actual), torch.permute(ttnn.to_torch(x), dims).contiguous())
    if layout == ttnn.TILE_LAYOUT and pad_value not in (None, 0.0) and dtype != ttnn.bfloat8_b:
        _same_values(
            ttnn.from_device(actual).to_torch_with_padded_shape(),
            ttnn.from_device(expected).to_torch_with_padded_shape(),
        )
    return actual, x


# --- dtype=INT32 / FLOAT32 / UINT32 (test_permute, 4d_wh, 4d_cn, 3D, 5d tiled, fp32 mantissa) ----------------

TILE_4D = [
    ((1, 1, 32, 64), (0, 1, 3, 2)),
    ((2, 2, 64, 64), (1, 0, 2, 3)),
    ((2, 2, 64, 64), (1, 0, 3, 2)),
    ((1, 8, 1500, 64), (0, 1, 3, 2)),
    ((2, 2, 32, 32), (0, 2, 1, 3)),
]


@pytest.mark.parametrize("shape, dims", TILE_4D, ids=[f"{s}-{d}" for s, d in TILE_4D])
@pytest.mark.parametrize("dtype", [ttnn.int32, ttnn.float32, ttnn.uint32, ttnn.bfloat16])
def test_tile_4d_dtypes(device, shape, dims, dtype):
    _run(device, shape, dims, dtype, ttnn.TILE_LAYOUT)


# --- dims not in the production list: every fixed-W / yw / whyx / other 4-D permutation (TILE) -----------------

ALL_4D = [p for p in itertools.permutations(range(4))]


@pytest.mark.parametrize("dims", ALL_4D, ids=[str(p) for p in ALL_4D])
@pytest.mark.parametrize("shape", [(2, 3, 33, 40), (32, 32, 32, 32)], ids=["ragged", "aligned"])
def test_tile_4d_every_permutation(device, shape, dims):
    _run(device, shape, dims, ttnn.int32, ttnn.TILE_LAYOUT)


@pytest.mark.parametrize("dims", [(2, 3, 0, 1), (3, 2, 1, 0), (0, 3, 2, 1), (1, 2, 3, 0)])
def test_tile_4d_large_bf16(device, dims):
    _run(device, (96, 96, 96, 96), dims, ttnn.bfloat16, ttnn.TILE_LAYOUT)


# --- rank 5 / 3 / 2 / 8, ROW_MAJOR and TILE ------------------------------------------------------------------

RM_5D = [
    ((7, 7, 7, 7, 7), (4, 3, 2, 1, 0)),
    ((7, 7, 7, 7, 7), (0, 1, 2, 4, 3)),
    ((7, 7, 7, 7, 7), (1, 0, 2, 3, 4)),
    ((8, 2, 2, 3, 4), (3, 1, 2, 0, 4)),
    ((1, 1370, 1, 3, 1280), (0, 3, 2, 1, 4)),
    ((1, 6, 256, 20, 50), (4, 0, 3, 2, 1)),
    ((6, 20, 50, 1, 256), (1, 3, 4, 0, 2)),
    ((3, 65, 3, 3, 65), (3, 0, 4, 1, 2)),
]


@pytest.mark.parametrize("shape, dims", RM_5D, ids=[f"{s}-{d}" for s, d in RM_5D])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32, ttnn.int32])
@pytest.mark.parametrize("memory_config", [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG], ids=["dram", "l1"])
def test_row_major_5d(device, shape, dims, dtype, memory_config):
    if memory_config == ttnn.L1_MEMORY_CONFIG and shape[1] == 1370:
        pytest.skip("large case in DRAM only")
    _run(device, shape, dims, dtype, ttnn.ROW_MAJOR_LAYOUT, memory_config)


TILE_ND = [
    ((10, 10, 10, 100, 100), (2, 1, 0, 3, 4)),
    ((10, 10, 10, 100, 100), (2, 1, 0, 4, 3)),
    ((2, 2, 67, 67, 65), (0, 1, 3, 2, 4)),
    ((7, 7, 7, 33, 33), (1, 3, 0, 2, 4)),
    ((1, 9, 91, 7, 9), (0, 3, 4, 1, 2)),
    ((33, 1, 17, 33, 33), (0, 1, 4, 2, 3)),
    ((33, 1, 17, 33, 33), (4, 2, 1, 0, 3)),
    ((33, 1, 17, 33, 33), (2, 3, 4, 0, 1)),
    ((1, 49, 768), (2, 0, 1)),
    ((1, 49, 768), (1, 2, 0)),
    ((1, 49, 768), (0, 2, 1)),
    ((64, 96), (1, 0)),
    ((2, 2, 2, 2, 2, 2, 32, 32), (5, 4, 3, 2, 1, 0, 7, 6)),
    ((2, 2, 2, 2, 2, 2, 32, 32), (5, 4, 3, 2, 1, 0, 6, 7)),
]


@pytest.mark.parametrize("shape, dims", TILE_ND, ids=[f"{s}-{d}" for s, d in TILE_ND])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32, ttnn.int32])
def test_tile_nd(device, shape, dims, dtype):
    _run(device, shape, dims, dtype, ttnn.TILE_LAYOUT)


LOW_RANK_RM = [(0,), (0, 1), (1, 0), (0, 1, 2), (0, 2, 1), (1, 2, 0), (1, 0, 2), (2, 0, 1), (2, 1, 0)]


@pytest.mark.parametrize("dims", LOW_RANK_RM, ids=[str(p) for p in LOW_RANK_RM])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32])
def test_row_major_low_rank(device, dims, dtype):
    shape = tuple(32 * (v + 1) for v in dims)
    _run(device, shape, dims, dtype, ttnn.ROW_MAJOR_LAYOUT)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32, ttnn.int32])
def test_row_major_rank6(device, dtype):
    _run(device, (1, 3, 16, 16, 16, 16), (0, 2, 4, 3, 5, 1), dtype, ttnn.ROW_MAJOR_LAYOUT)


# --- pad_value 35.0 / -inf, identity, squeeze, nil volume, short dims -----------------------------------------


@pytest.mark.parametrize("pad_value", [35.0, float("-inf"), 0.0])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
def test_pad_value(device, pad_value, dtype):
    _run(device, (7, 7, 7, 17, 17), (0, 1, 4, 3, 2), dtype, ttnn.TILE_LAYOUT, pad_value=pad_value)


@pytest.mark.parametrize("pad_value", [7.0, 0.0])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32, ttnn.uint32, ttnn.int32])
def test_pad_value_rows(device, pad_value, dtype):
    _run(device, (2, 3, 32, 64), (0, 2, 1, 3), dtype, ttnn.TILE_LAYOUT, pad_value=pad_value)


def test_pad_value_elements(device):
    _run(device, (2, 11, 33, 17), (3, 2, 1, 0), ttnn.bfloat16, ttnn.TILE_LAYOUT, pad_value=0.0)


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
def test_identity_returns_input(device, layout):
    out, x = _run(device, (1, 1, 32, 32), (0, 1, 2, 3), ttnn.int32, layout)
    assert out.buffer_address() == x.buffer_address()


def test_identity_to_other_placement(device):
    _run(device, (1, 1, 32, 32), (0, 1, 2, 3), ttnn.bfloat16, ttnn.TILE_LAYOUT, out_memory_config=ttnn.L1_MEMORY_CONFIG)


def test_squeeze_identity(device):
    _run(device, (1, 1, 3), (0, 1, 2), ttnn.bfloat16, ttnn.TILE_LAYOUT)


def test_nil_volume(device):
    torch_input = torch.zeros((1, 0, 30, 32), dtype=torch.bfloat16)
    x = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device)
    out = g6_permute(x, (0, 1, 3, 2))
    assert list(out.shape) == [1, 0, 32, 30]


def test_short_dims_raise_like_ttnn(device, expect_error):
    x = ttnn.from_torch(_random(ttnn.bfloat16, (1, 1, 32, 64)), layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "does not match the length of the desired ordering"):
        g6_permute(x, (0, 1, 2))


# Refinement 9: test_permute.py::test_permute_on_4D_tensor_with_smaller_tuple_size (bf16 / int32, (1, 1, 32, 64),
# dims (0, 1, 2)). ttnn.permute's answer to a dims list whose length differs from the rank is a RuntimeError
# (TT_FATAL input_rank == dims.size(), "The number of dimensions in the tensor input does not match the length
# of the desired ordering") in every dtype / layout — no tensor. g6_permute gives the same answer, before any
# device work.
@pytest.mark.parametrize("dims", [(0, 1, 2), (0, 1), (2,), (0, 1, 2, 3, 4)])
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32])
def test_dims_length_mismatch_like_ttnn(device, dtype, layout, dims, expect_error):
    message = "The number of dimensions in the tensor input does not match the length of the desired ordering"
    x = ttnn.from_torch(_random(dtype, (1, 1, 32, 64)), dtype=dtype, layout=layout, device=device)
    with expect_error(RuntimeError, message):
        ttnn.permute(x, dims)
    with expect_error(RuntimeError, message):
        g6_permute(x, dims)


# --- bfloat8_b (test_permute_bfloat8, docstring test, multi-device) -------------------------------------------


@pytest.mark.parametrize(
    "shape, dims",
    [
        ((1, 160, 32, 32), (0, 2, 3, 1)),
        ((2, 3, 32, 64), (0, 2, 1, 3)),
        ((2, 3, 32, 64), (0, 1, 3, 2)),
        ((32, 1, 160, 64), (0, 1, 3, 2)),
    ],
)
def test_bfloat8_b(device, shape, dims):
    _run(device, shape, dims, ttnn.bfloat8_b, ttnn.TILE_LAYOUT)


# --- docstring dtypes and layouts, interleaved DRAM and L1 ----------------------------------------------------

DOC_CELLS = [
    (dt, lay)
    for dt in (ttnn.bfloat16, ttnn.float32, ttnn.int32, ttnn.uint32)
    for lay in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT)
] + [(ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT)]


@pytest.mark.parametrize("dtype, layout", DOC_CELLS, ids=[f"{d}-{l}" for d, l in DOC_CELLS])
@pytest.mark.parametrize("buffer_type", [ttnn.BufferType.DRAM, ttnn.BufferType.L1], ids=["dram", "l1"])
@pytest.mark.parametrize("dims", [(0, 2, 1, 3), (0, -2, 1, -1), (0, 1, 3, 2)], ids=["0213", "neg", "0132"])
def test_docstring_cells(device, dtype, layout, buffer_type, dims):
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, buffer_type)
    _run(device, (2, 3, 32, 64), dims, dtype, layout, mc, out_memory_config=mc)
    if layout == ttnn.TILE_LAYOUT and dims == (0, 2, 1, 3):
        _run(device, (2, 3, 32, 64), dims, dtype, layout, mc, out_memory_config=mc, pad_value=7.0)


# --- sharded: HEIGHT_SHARDED L1 input and / or output (test_permute_sharded, test_reshape) --------------------


@pytest.mark.parametrize("dims", [(0, 2, 3, 1), (0, 3, 2, 1), (1, 2, 3, 0), (1, 3, 2, 0)])
@pytest.mark.parametrize("input_sharded", [False, True], ids=["dram_in", "sharded_in"])
def test_height_sharded_row_major(device, dims, input_sharded):
    shape = (16, 8, 224, 224)
    out_shape = [shape[d] for d in dims]
    grid = ttnn.CoreGrid(x=8, y=8)
    in_mc = (
        ttnn.create_sharded_memory_config(shape, core_grid=grid, strategy=ttnn.ShardStrategy.HEIGHT)
        if input_sharded
        else ttnn.DRAM_MEMORY_CONFIG
    )
    out_mc = ttnn.create_sharded_memory_config(out_shape, core_grid=grid, strategy=ttnn.ShardStrategy.HEIGHT)
    _run(device, shape, dims, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, in_mc, out_memory_config=out_mc)


@pytest.mark.parametrize("dims", [(1, 0, 2, 3), (0, 1, 3, 2)])
@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT])
def test_height_sharded_derived_output(device, dims, layout):
    shape = (16, 4, 64, 64)
    mc = ttnn.create_sharded_memory_config(shape, ttnn.CoreGrid(x=8, y=8), strategy=ttnn.ShardStrategy.HEIGHT)
    _run(device, shape, dims, ttnn.bfloat16, layout, mc)


def test_height_sharded_view_permute(device):
    n, c, h, w = 16, 4, 64, 64
    mc = ttnn.create_sharded_memory_config((n, c, h, w), ttnn.CoreGrid(x=8, y=8), strategy=ttnn.ShardStrategy.HEIGHT)
    torch_input = torch.rand((n, c, h, w), dtype=torch.bfloat16)
    x = ttnn.from_torch(torch_input, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mc)
    v = ttnn.experimental.view(x, n, c, h * 2, w // 2)
    expected = ttnn.permute(v, (1, 0, 2, 3))
    actual = g6_permute(v, (1, 0, 2, 3))
    assert actual.memory_config() == expected.memory_config()
    _same_values(ttnn.to_torch(actual), ttnn.to_torch(expected))


# --- rm_block_transpose with K and / or W chunked (partial sticks on both sides) -------------------------------

CHUNKED_RM = [
    ((2, 4096, 300), (0, 2, 1), ttnn.bfloat16),
    ((3, 100, 5000), (0, 2, 1), ttnn.float32),
    ((2, 1000, 9000), (0, 2, 1), ttnn.uint8),
    ((1, 3, 2500, 77), (3, 1, 0, 2), ttnn.int32),
]


@pytest.mark.parametrize("shape, dims, dtype", CHUNKED_RM, ids=[f"{s}-{d}-{t}" for s, d, t in CHUNKED_RM])
def test_row_major_chunked_blocks(device, shape, dims, dtype):
    _run(device, shape, dims, dtype, ttnn.ROW_MAJOR_LAYOUT)

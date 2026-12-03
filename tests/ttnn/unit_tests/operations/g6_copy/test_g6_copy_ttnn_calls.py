# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 4: every call form ttnn's own unit tests make to ttnn.copy
(tests/ttnn/unit_tests/base_functionality/test_copy.py, listed in
ttnn/ttnn/operations/g6_copy/ttnn_unit_test_refusals.md), replayed on g6_copy and compared with
ttnn.copy run on the same source: values bit for bit, shape, padded shape, dtype, layout and memory
config of the destination. g6_copy has no native fallback, so a refusal fails the test."""

import math

import pytest
import torch

import ttnn
from ttnn.operations.g6_copy import g6_copy


def _grid(*ranges):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*a), ttnn.CoreCoord(*b)) for a, b in ranges])


def _sharded(layout, grid, shard_shape):
    return ttnn.MemoryConfig(
        layout, ttnn.BufferType.L1, ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    )


def _source_torch(shape, dtype):
    if dtype in (ttnn.uint32, ttnn.int32):
        return torch.randint(1, 100, shape, dtype=torch.int32)
    if dtype == ttnn.uint16:
        return torch.randint(0, 1000, shape, dtype=torch.int16)
    return torch.randn(shape)


def _zeros_torch(shape, dtype):
    return torch.zeros(shape, dtype=torch.int16 if dtype == ttnn.uint16 else torch.float32)


def _make(t, dtype, layout, device, memory_config):
    if dtype == ttnn.fp8_e4m3:
        bf16 = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=memory_config)
        return ttnn.typecast(bf16, ttnn.fp8_e4m3)
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, memory_config=memory_config)


def _host(t):
    return ttnn.to_torch(ttnn.typecast(t, ttnn.bfloat16) if t.dtype == ttnn.fp8_e4m3 else t)


def _replay(device, shape, dtype, layout, src_mc, dst_mc):
    torch.manual_seed(2005)
    source = _make(_source_torch(shape, dtype), dtype, layout, device, src_mc)
    ours = _make(_zeros_torch(shape, dtype), dtype, layout, device, dst_mc)
    stock = _make(_zeros_torch(shape, dtype), dtype, layout, device, dst_mc)

    returned = g6_copy(source, ours)
    ttnn.copy(source, stock)

    assert returned is ours
    for attr in ("shape", "padded_shape"):
        assert tuple(getattr(ours, attr)) == tuple(getattr(stock, attr)), attr
    assert ours.dtype == stock.dtype and ours.layout == stock.layout
    assert ours.memory_config() == stock.memory_config()
    expected, actual = _host(stock), _host(ours)
    assert torch.equal(expected, actual), f"max diff {(expected.float() - actual.float()).abs().max()}"
    assert torch.equal(_host(source), actual)


# test_copy: int dtypes, both layouts, DRAM interleaved.
@pytest.mark.parametrize("shape", [[1, 1, 32, 256], [64, 64], [9, 32, 768], [128]])
@pytest.mark.parametrize("dtype", [ttnn.uint32, ttnn.int32])
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
def test_copy_int(device, shape, dtype, layout):
    _replay(device, shape, dtype, layout, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG)


# test_copy_uint16: row major, DRAM interleaved, rows down to 8 B.
@pytest.mark.parametrize("shape", [[1, 1, 32, 256], [64, 64], [512, 6], [512, 4], [512, 10]])
def test_copy_uint16(device, shape):
    _replay(device, shape, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG)


# test_copy_fp8_e4m3_row_major_sharded_to_interleaved: L1 height sharded source, DRAM destination.
def test_copy_fp8_height_sharded_to_dram(device):
    mc = _sharded(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, _grid(((0, 0), (0, 0))), (32, 64))
    _replay(device, [1, 1, 32, 64], ttnn.fp8_e4m3, ttnn.ROW_MAJOR_LAYOUT, mc, ttnn.DRAM_MEMORY_CONFIG)


_SHARDED_FORMS = {
    # test_copy_block_sharded
    "block": ([128, 64], ttnn.TensorMemoryLayout.BLOCK_SHARDED, _grid(((0, 0), (1, 1))), (64, 32)),
    # test_copy_width_sharded
    "width": (
        [1, 2, 96, 128],
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        _grid(((0, 0), (0, 0)), ((0, 4), (0, 4))),
        (192, 64),
    ),
    # test_copy_height_sharded
    "height": (
        [512, 64],
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        _grid(((0, 0), (0, 1)), ((2, 0), (3, 1)), ((0, 4), (0, 5))),
        (64, 64),
    ),
}


@pytest.mark.parametrize("form", list(_SHARDED_FORMS))
@pytest.mark.parametrize("dtype", [ttnn.uint32, ttnn.bfloat16])
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
def test_copy_sharded(device, form, dtype, layout):
    shape, scheme, grid, shard_shape = _SHARDED_FORMS[form]
    mc = _sharded(scheme, grid, shard_shape)
    _replay(device, shape, dtype, layout, mc, mc)


# test_copy_width_sharded_unaligned_shard_width: 25-element (50 B) shard rows.
def test_copy_width_sharded_unaligned_shard_width(device):
    mc = _sharded(ttnn.TensorMemoryLayout.WIDTH_SHARDED, _grid(((0, 0), (3, 0))), (64, 25))
    _replay(device, [1, 1, 64, 100], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mc, mc)


# Beyond the replayed forms: a multi-shard height-sharded TILE source into DRAM (page order across cores)
# and an L1-interleaved copy (the flat split without the DRAM bank-row map).
def test_copy_height_sharded_tile_to_dram(device):
    mc = _sharded(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, _grid(((0, 0), (3, 1))), (64, 64))
    _replay(device, [512, 64], ttnn.bfloat16, ttnn.TILE_LAYOUT, mc, ttnn.DRAM_MEMORY_CONFIG)


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT])
def test_copy_l1_interleaved(device, layout):
    _replay(device, [2, 3, 64, 96], ttnn.bfloat16, layout, ttnn.L1_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG)

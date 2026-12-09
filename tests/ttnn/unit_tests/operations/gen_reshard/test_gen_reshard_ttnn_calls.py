# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 3: gen_reshard answers every ttnn.reshard call of ttnn's own unit tests.

Replays the call forms listed in ttnn_unit_test_refusals.md (test_core.py::test_reshard_conv:
bfloat16 TILE, BLOCK_SHARDED L1 on a 1x3 grid -> BLOCK_SHARDED L1 on a 1x4 grid, row-major) and
compares each result with ttnn.reshard run on the same input: values (bit-exact), shape, padded
shape, dtype, layout and memory config. Also covers ttnn.reshard's argument forms
(positional, output_memory_config=, output_tensor=) and the other tiled dtypes in SUPPORTED.
"""

import pytest
import torch
import ttnn

from ttnn.operations.gen_reshard import gen_reshard

# The two calls of test_core.py::test_reshard_conv.
CONV_CALLS = [
    ([1, 1, 224, 384], ttnn.CoreGrid(y=1, x=3), ttnn.CoreGrid(y=1, x=4)),
    ([1, 1, 64, 384], ttnn.CoreGrid(y=1, x=3), ttnn.CoreGrid(y=1, x=4)),
]


def _block_cfg(shape, core_grid):
    return ttnn.create_sharded_memory_config(
        shape=shape,
        core_grid=core_grid,
        strategy=ttnn.ShardStrategy.BLOCK,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
    )


def _make(device, shape, dtype, cfg):
    if dtype in (ttnn.uint8, ttnn.uint16, ttnn.uint32, ttnn.int32):
        hi = {ttnn.uint8: 255, ttnn.uint16: 65535, ttnn.uint32: 1 << 30, ttnn.int32: 1 << 30}[dtype]
        torch_dtype = {
            ttnn.uint8: torch.uint8,
            ttnn.uint16: torch.int32,
            ttnn.uint32: torch.int32,
            ttnn.int32: torch.int32,
        }[dtype]
        t = torch.randint(0, hi, shape, dtype=torch.int64).to(torch_dtype)
    elif dtype == ttnn.float32:
        t = torch.randn(shape, dtype=torch.float32)
    else:
        t = torch.randn(shape, dtype=torch.bfloat16)
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=cfg)


def _assert_same(got, want):
    assert list(got.shape) == list(want.shape)
    assert list(got.padded_shape) == list(want.padded_shape)
    assert got.dtype == want.dtype
    assert got.layout == want.layout
    assert got.memory_config() == want.memory_config()
    g, w = ttnn.to_torch(got), ttnn.to_torch(want)
    assert g.dtype == w.dtype
    assert torch.equal(g, w), "values differ from ttnn.reshard"


@pytest.mark.parametrize("shape, grid_in, grid_out", CONV_CALLS, ids=["224x384", "64x384"])
def test_reshard_conv_calls(device, shape, grid_in, grid_out):
    torch.manual_seed(0)
    x = _make(device, shape, ttnn.bfloat16, _block_cfg(shape, grid_in))
    out_cfg = _block_cfg(shape, grid_out)
    _assert_same(gen_reshard(x, out_cfg), ttnn.reshard(x, out_cfg))


@pytest.mark.parametrize("form", ["positional", "output_memory_config", "output_tensor"])
def test_call_forms(device, form):
    shape, grid_in, grid_out = CONV_CALLS[0]
    torch.manual_seed(1)
    x = _make(device, shape, ttnn.bfloat16, _block_cfg(shape, grid_in))
    out_cfg = _block_cfg(shape, grid_out)
    want = ttnn.reshard(x, out_cfg)
    if form == "positional":
        got = gen_reshard(x, out_cfg)
    elif form == "output_memory_config":
        got = gen_reshard(x, output_memory_config=out_cfg)
    else:
        dst = ttnn.allocate_tensor_on_device(x.shape, x.dtype, x.layout, device, out_cfg)
        got = gen_reshard(x, out_cfg, dst)
        assert got.buffer_address() == dst.buffer_address()
    _assert_same(got, want)


@pytest.mark.parametrize(
    "dtype",
    [ttnn.bfloat16, ttnn.float32, ttnn.bfloat4_b, ttnn.uint16, ttnn.uint32, ttnn.int32],
    ids=lambda d: str(d).split(".")[-1],
)
def test_dtypes(device, dtype):
    shape, grid_in, grid_out = CONV_CALLS[0]
    torch.manual_seed(2)
    x = _make(device, shape, dtype, _block_cfg(shape, grid_in))
    out_cfg = _block_cfg(shape, grid_out)
    _assert_same(gen_reshard(x, out_cfg), ttnn.reshard(x, out_cfg))


def test_production_pair_bfloat16(device):
    """The production placement pair P (Panoptic case 4) with bfloat16 tiles."""
    shape = [1, 1, 2048, 1024]
    rm = ttnn.ShardOrientation.ROW_MAJOR

    def cfg(x1, y1, sh):
        cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(x1, y1))})
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.BLOCK_SHARDED, ttnn.BufferType.L1, ttnn.ShardSpec(cores, sh, rm)
        )

    torch.manual_seed(3)
    x = _make(device, shape, ttnn.bfloat16, cfg(10, 9, [224, 96]))
    out_cfg = cfg(7, 7, [256, 128])
    _assert_same(gen_reshard(x, out_cfg), ttnn.reshard(x, out_cfg))

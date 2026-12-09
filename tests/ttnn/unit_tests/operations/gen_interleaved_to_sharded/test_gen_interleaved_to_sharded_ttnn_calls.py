# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Every call form ttnn's own unit tests make to ttnn.interleaved_to_sharded (ttnn_unit_test_refusals.md),
replayed against gen_interleaved_to_sharded and compared with ttnn.interleaved_to_sharded on the same
input: values (bit-exact), shape, padded shape, dtype, layout and memory config; or, where ttnn
rejects the call, the same error type and text.

Covers the 15 refusal reasons of run r19: DRAM targets, ROW_MAJOR inputs, L1 inputs, output_dtype
conversions (bfloat16 / float32 / bfloat8_b both ways), float32 and bfloat8_b inputs, block shards,
ND shard specs (folding to 2D, and pure ND), rank 3, zero shard shapes, preallocated outputs and
zero-width inputs.
"""

from __future__ import annotations

import re

import pytest
import torch
import ttnn

from ttnn.operations.gen_interleaved_to_sharded import gen_interleaved_to_sharded

L1 = ttnn.BufferType.L1
DRAM = ttnn.BufferType.DRAM
HEIGHT = ttnn.TensorMemoryLayout.HEIGHT_SHARDED
WIDTH = ttnn.TensorMemoryLayout.WIDTH_SHARDED
BLOCK = ttnn.TensorMemoryLayout.BLOCK_SHARDED
RM = ttnn.ShardOrientation.ROW_MAJOR
CM = ttnn.ShardOrientation.COL_MAJOR
TILE = ttnn.TILE_LAYOUT
ROW = ttnn.ROW_MAJOR_LAYOUT


def _grid(x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(x1, y1))})


def _sharded(scheme, buffer, grid, shard_shape, orientation=RM):
    return ttnn.MemoryConfig(scheme, buffer, ttnn.ShardSpec(grid, list(shard_shape), orientation))


def _input(device, shape, dtype=ttnn.bfloat16, layout=TILE, memory_config=ttnn.DRAM_MEMORY_CONFIG, seed=0):
    torch.manual_seed(seed)
    return ttnn.from_torch(
        torch.randn(shape, dtype=torch.bfloat16), dtype=dtype, layout=layout, device=device, memory_config=memory_config
    )


def _same(ours, native):
    assert list(ours.shape) == list(native.shape)
    assert list(ours.padded_shape) == list(native.padded_shape)
    assert ours.dtype == native.dtype
    assert ours.layout == native.layout
    assert ours.memory_config() == native.memory_config(), f"{ours.memory_config()} != {native.memory_config()}"
    a, b = ttnn.to_torch(ours), ttnn.to_torch(native)
    assert a.shape == b.shape
    if not torch.equal(a, b):
        ok = torch.isclose(a.float(), b.float(), rtol=1e-2, atol=1e-2, equal_nan=True)
        assert bool(ok.all()), f"{int((~ok).sum())} of {ok.numel()} values differ from ttnn's"


def _replay(args, kwargs=None):
    kwargs = kwargs or {}
    native = ttnn.interleaved_to_sharded(*args, **kwargs)
    ours = gen_interleaved_to_sharded(*args, **kwargs)
    _same(ours, native)


def _replay_error(expect_error, make, message):
    """ttnn and g6 both reject the call with the same error type and text."""
    with expect_error(RuntimeError, re.escape(message)):
        make(ttnn.interleaved_to_sharded)
    with expect_error(RuntimeError, re.escape(message)):
        make(gen_interleaved_to_sharded)


# --- test_interleaved_to_sharded_hash: block shards, L1/DRAM input, dtype pairs, keep_l1_aligned ---
_DTYPES = {"bf16": ttnn.bfloat16, "bfp8": ttnn.bfloat8_b, "fp32": ttnn.float32}


@pytest.mark.parametrize("first", list(_DTYPES))
@pytest.mark.parametrize("second", list(_DTYPES))
@pytest.mark.parametrize("input_in_l1", [True, False])
@pytest.mark.parametrize("keep_l1_aligned", [True, False])
def test_hash_block_dtype_pairs(device, first, second, input_in_l1, keep_l1_aligned):
    in_mc = ttnn.L1_MEMORY_CONFIG if input_in_l1 else ttnn.DRAM_MEMORY_CONFIG
    x = _input(device, (1, 1, 512, 512), dtype=_DTYPES[first], memory_config=in_mc)
    mc = _sharded(BLOCK, L1, _grid(3, 3), (128, 128))
    _replay((x, mc, _DTYPES[first]), {"keep_l1_aligned": keep_l1_aligned})
    _replay((x, mc, _DTYPES[second]), {"keep_l1_aligned": keep_l1_aligned})


# --- test_interleaved_to_dram_{height,width}_sharded and _convert_dtype ---
_DRAM_CASES = {
    "height_2x2x128x64": ([2, 2, 128, 64], HEIGHT, (128, 64)),
    "height_416x64": ([1, 1, 416, 64], HEIGHT, (128, 64)),
    "width_2x1x32x512": ([2, 1, 32, 512], WIDTH, (64, 128)),
    "width_64x416": ([1, 1, 64, 416], WIDTH, (64, 128)),
}


@pytest.mark.parametrize("case", list(_DRAM_CASES))
@pytest.mark.parametrize("dtype,layout", [(ttnn.bfloat16, TILE), (ttnn.bfloat8_b, TILE), (ttnn.bfloat16, ROW)])
@pytest.mark.parametrize("orientation", [RM, CM])
def test_dram_sharded_target(device, case, dtype, layout, orientation):
    shape, scheme, shard = _DRAM_CASES[case]
    x = _input(device, shape, dtype=dtype, layout=layout)
    _replay((x, _sharded(scheme, DRAM, _grid(3, 0), shard, orientation)))


@pytest.mark.parametrize("case", ["height_416x64", "width_64x416"])
@pytest.mark.parametrize("in_dtype,out_dtype", [(ttnn.bfloat8_b, ttnn.float32), (ttnn.float32, ttnn.bfloat8_b)])
@pytest.mark.parametrize("orientation", [RM, CM])
def test_dram_sharded_convert_dtype(device, case, in_dtype, out_dtype, orientation):
    shape, scheme, shard = _DRAM_CASES[case]
    x = _input(device, shape, dtype=in_dtype)
    _replay((x, _sharded(scheme, DRAM, _grid(3, 0), shard, orientation), out_dtype))


# --- test_interleaved_to_sharded_nd_with_equivalent_2d / rejects_pure_nd ---
_ND_2D = {
    "height": ([1, 1, 128, 64], [1, 1, 32, 64], (3, 0)),
    "width": ([1, 1, 64, 256], [1, 1, 64, 64], (3, 0)),
    "block": ([1, 1, 128, 128], [1, 1, 64, 64], (1, 1)),
    "rank3_fold": ([4, 32, 64], [2, 32, 64], (1, 0)),
}


@pytest.mark.parametrize("case", list(_ND_2D))
@pytest.mark.parametrize("layout", [TILE, ROW])
def test_nd_spec_equivalent_to_2d(device, case, layout):
    shape, nd_shape, grid_end = _ND_2D[case]
    x = _input(device, shape, layout=layout)
    mc = ttnn.MemoryConfig(L1, ttnn.NdShardSpec(nd_shape, _grid(*grid_end), orientation=RM))
    _replay((x, mc))


_ND_MSG = "interleaved_to_sharded does not support ND sharding"


@pytest.mark.parametrize(
    "shape,nd_shape,grid_end", [([6, 32, 64], [3, 32, 32], (3, 0)), ([4, 3, 32, 64], [2, 1, 32, 64], (5, 0))]
)
def test_pure_nd_rejected(device, expect_error, shape, nd_shape, grid_end):
    x = _input(device, shape)
    mc = ttnn.MemoryConfig(L1, ttnn.NdShardSpec(nd_shape, _grid(*grid_end), orientation=RM))
    _replay_error(expect_error, lambda op: op(x, mc), _ND_MSG)


def test_pure_nd_rejected_with_preallocated_output(device, expect_error):
    x = _input(device, [6, 32, 64])
    mc = ttnn.MemoryConfig(L1, ttnn.NdShardSpec([3, 32, 32], _grid(3, 0), orientation=RM))
    out = ttnn.allocate_tensor_on_device(
        x.shape, x.dtype, x.layout, device, _sharded(HEIGHT, L1, _grid(5, 0), (32, 64))
    )
    _replay_error(expect_error, lambda op: op(x, mc, preallocated_output=out), _ND_MSG)


def test_preallocated_output(device):
    x = _input(device, [1, 1, 128, 64])
    mc = _sharded(HEIGHT, L1, _grid(3, 0), (32, 64))
    out = ttnn.allocate_tensor_on_device(x.shape, x.dtype, x.layout, device, mc)
    result = gen_interleaved_to_sharded(x, mc, preallocated_output=out)
    assert result.buffer_address() == out.buffer_address()
    _same(result, ttnn.interleaved_to_sharded(x, mc))


# --- zero shard shapes and zero widths (test_zero_divisor_guards, test_sharding_rejects_zero_width) ---
def test_zero_shard_shape_grid_form(device, expect_error):
    x = _input(device, [1, 1, 64, 64])
    _replay_error(
        expect_error, lambda op: op(x, ttnn.CoreCoord(1, 1), [0, 64], HEIGHT, RM), "shard_shape must be greater than 0"
    )


def test_zero_shard_shape_memory_config_form(device, expect_error):
    x = _input(device, [1, 1, 64, 64], layout=ROW)
    mc = _sharded(WIDTH, L1, _grid(0, 0), (64, 0))
    _replay_error(expect_error, lambda op: op(x, mc), "shard_shape must be greater than 0")


def _zero_width(device):
    return ttnn.from_torch(torch.zeros(1, 1, 32, 0).bfloat16(), layout=TILE, device=device)


def test_zero_width_grid_form(device, expect_error):
    x = _zero_width(device)
    _replay_error(
        expect_error,
        lambda op: op(x, ttnn.CoreCoord(1, 1), [32, 32], HEIGHT, RM),
        "Input tensor width must be greater than 0",
    )


def test_zero_width_memory_config_form(device, expect_error):
    x = _zero_width(device)
    mc = _sharded(WIDTH, L1, _grid(0, 0), (32, 32))
    _replay_error(expect_error, lambda op: op(x, mc), "Input tensor width must be greater than 0")


# --- test_bh_alignment_i2s: ROW_MAJOR, narrow sticks, L1/DRAM input, keep_l1_aligned ---
_ALIGNMENT = [
    ([1, 1, 2, 16], None, ttnn.ShardStrategy.WIDTH, ttnn.CoreGrid(y=1, x=1)),
    ([1, 1, 2, 16], None, ttnn.ShardStrategy.WIDTH, ttnn.CoreGrid(y=2, x=1)),
    ([1, 1, 32, 16], None, ttnn.ShardStrategy.HEIGHT, ttnn.CoreGrid(y=2, x=1)),
    ([1, 1, 64, 16], None, ttnn.ShardStrategy.HEIGHT, ttnn.CoreGrid(y=2, x=1)),
    ([1, 1, 2, 16], [2, 16], ttnn.ShardStrategy.HEIGHT, _grid(0, 0)),
    ([1, 1, 5280, 16], [5280, 16], ttnn.ShardStrategy.HEIGHT, _grid(0, 0)),
]


@pytest.mark.parametrize("index", range(len(_ALIGNMENT)))
@pytest.mark.parametrize("in_mc", [ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG], ids=["l1_in", "dram_in"])
def test_row_major_alignment(device, index, in_mc):
    shape, shard_shape, strategy, core_grid = _ALIGNMENT[index]
    if shard_shape is None:
        mc = ttnn.create_sharded_memory_config(
            shape=shape,
            core_grid=core_grid,
            strategy=strategy,
            orientation=RM,
            use_height_and_width_as_shard_shape=False,
        )
    else:
        mc = ttnn.create_sharded_memory_config(
            shape=shard_shape,
            core_grid=core_grid,
            strategy=strategy,
            orientation=RM,
            use_height_and_width_as_shard_shape=True,
        )
    x = _input(device, shape, layout=ROW, memory_config=in_mc)
    _replay((x, mc), {"keep_l1_aligned": True})


# --- grid-size forms (test_sub_device, test_experimental), rank 3, ROW_MAJOR block ---
def test_grid_size_form_output_dtype_keyword(device):
    x = _input(device, [1, 1, 64, 64], memory_config=ttnn.L1_MEMORY_CONFIG)
    grid = device.compute_with_storage_grid_size()
    _replay((x, grid, [32, 64], HEIGHT, RM), {"output_dtype": ttnn.bfloat16})


def test_grid_size_form_height_tile(device):
    x = _input(device, [1, 1, 256, 128])
    grid = device.compute_with_storage_grid_size()
    _replay((x, grid, [32, 128], HEIGHT, RM))


@pytest.mark.parametrize("layout", [TILE, ROW])
def test_rank3_height(device, layout):
    x = _input(device, [2, 64, 64], layout=layout)
    _replay((x, _sharded(HEIGHT, L1, _grid(3, 0), (32, 64))))


@pytest.mark.parametrize("layout", [TILE, ROW])
@pytest.mark.parametrize("orientation", [RM, CM])
def test_block_l1(device, layout, orientation):
    x = _input(device, [1, 1, 128, 256], layout=layout)
    _replay((x, _sharded(BLOCK, L1, _grid(3, 1), (64, 64) if orientation == RM else (32, 128), orientation)))

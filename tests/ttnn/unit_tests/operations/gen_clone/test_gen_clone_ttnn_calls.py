# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 4: every call form of ttnn_unit_test_refusals.md, replayed on gen_clone and on ttnn.clone.

Each case builds the input the way ttnn's own test does (tests/ttnn/unit_tests/operations/data_movement/
test_clone.py), calls both ops with the same arguments and compares the outputs: shape, padded shape,
dtype, layout, memory config, and the values bit for bit, conversions included: with the same DEST width
(compute_kernel_config, default 16-bit as stock) the unpack/pack conversion rounds exactly as ttnn.clone's. Before Refinement 4 every case here was
refused by gen_clone (it took DRAM interleaved inputs in their own placement and dtype only).

The refusal reasons, with their counts in ttnn's tests:
- L1 interleaved input (8), memory_config differing from the input's (4 + 4)
- HEIGHT / BLOCK / WIDTH sharded input (7 / 6 / 4)
- dtype bfloat16 -> float32 (4) and float32 -> bfloat16 (3)
- sub_core_grids (2)
"""

import pytest
import torch
import ttnn

from ttnn.operations.gen_clone import gen_clone

DRAM = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)
L1 = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)

_TORCH = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32, ttnn.int32: torch.int32}


def _torch_input(shape, dtype):
    if dtype == ttnn.int32:
        return torch.randint(low=-10, high=11, size=shape, dtype=torch.int32)
    return 2 * torch.rand(size=shape, dtype=_TORCH[dtype]) - 1


def _compare(got, want, exact):
    assert list(got.shape) == list(want.shape), (got.shape, want.shape)
    assert list(got.padded_shape) == list(want.padded_shape), (got.padded_shape, want.padded_shape)
    assert got.dtype == want.dtype, (got.dtype, want.dtype)
    assert got.layout == want.layout, (got.layout, want.layout)
    assert got.memory_config() == want.memory_config(), (got.memory_config(), want.memory_config())
    got_t, want_t = ttnn.to_torch(got), ttnn.to_torch(want)
    if exact:
        assert torch.equal(got_t, want_t), f"max diff {(got_t.float() - want_t.float()).abs().max()}"
    else:
        assert torch.allclose(got_t.float(), want_t.float(), rtol=0.01, atol=0.01)


def _replay(ttnn_input, exact=True, **kwargs):
    got = gen_clone(ttnn_input, **kwargs)
    want = ttnn.clone(ttnn_input, **kwargs)
    _compare(got, want, exact)
    return got


# --- interleaved placements: test_clone_memory_config ([1, 3, 320, 384]) -----------------------------


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.int32], ids=["bf16", "int32"])
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "rm"])
@pytest.mark.parametrize(
    "in_mc,out_mc",
    [(L1, None), (L1, L1), (L1, DRAM), (DRAM, L1), (DRAM, DRAM)],
    ids=["l1_none", "l1_l1", "l1_dram", "dram_l1", "dram_dram"],
)
def test_interleaved_placements(device, in_mc, out_mc, layout, dtype):
    torch.manual_seed(2024)
    torch_input = _torch_input([1, 3, 320, 384], dtype)
    ttnn_input = ttnn.from_torch(torch_input, device=device, dtype=dtype, layout=layout, memory_config=in_mc)
    _replay(ttnn_input, memory_config=out_mc)


@pytest.mark.parametrize(
    "shape", [[10], [10, 10], [1, 1, 1, 30], [38, 2, 99, 182]], ids=lambda s: "x".join(map(str, s))
)
def test_small_row_major_pages_l1_to_dram(device, shape):
    """Row-major pages smaller than the DRAM alignment: the L1 and DRAM aligned pages differ."""
    torch.manual_seed(2024)
    torch_input = _torch_input(shape, ttnn.bfloat16)
    ttnn_input = ttnn.from_torch(
        torch_input, device=device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=L1
    )
    _replay(ttnn_input, memory_config=DRAM)
    ttnn_dram = ttnn.from_torch(
        torch_input, device=device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM
    )
    _replay(ttnn_dram, memory_config=L1)


# --- sharded: test_clone_sharded_tilized / _row_major / _non_rectangular_grid ------------------------


def _grid_for(device, shape):
    grid = device.compute_with_storage_grid_size()
    x, y = grid.x, grid.y
    while shape[-1] % x != 0:
        x -= 1
    while shape[-2] % y != 0:
        y -= 1
    return ttnn.CoreGrid(y=y, x=x)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "f32"])
@pytest.mark.parametrize(
    "orientation", [ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR], ids=["rm", "cm"]
)
@pytest.mark.parametrize(
    "strategy", [ttnn.ShardStrategy.HEIGHT, ttnn.ShardStrategy.WIDTH, ttnn.ShardStrategy.BLOCK], ids=["h", "w", "b"]
)
def test_sharded_tilized(device, strategy, orientation, dtype):
    torch.manual_seed(2024)
    shape = [1, 1, 64 * 32, 64 * 32]
    mc = ttnn.create_sharded_memory_config(
        shape=shape, core_grid=_grid_for(device, shape), strategy=strategy, orientation=orientation
    )
    ttnn_input = ttnn.from_torch(
        _torch_input(shape, dtype), device=device, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=mc
    )
    _replay(ttnn_input, memory_config=mc)


def test_sharded_tilized_non_rectangular_grid(device):
    torch.manual_seed(2024)
    grid = ttnn.CoreRangeSet(
        {
            ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0)),
            ttnn.CoreRange(ttnn.CoreCoord(0, 1), ttnn.CoreCoord(1, 1)),
        }
    )
    shape = [1, 1, 320, 64]
    mc = ttnn.create_sharded_memory_config(
        shape=(32, 64),
        core_grid=grid,
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )
    ttnn_input = ttnn.from_torch(
        _torch_input(shape, ttnn.bfloat16),
        device=device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=mc,
    )
    _replay(ttnn_input, memory_config=mc)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "f32"])
@pytest.mark.parametrize("strategy", [ttnn.ShardStrategy.HEIGHT, ttnn.ShardStrategy.BLOCK], ids=["h", "b"])
def test_sharded_row_major(device, strategy, dtype):
    torch.manual_seed(2024)
    shape = [1, 1, 128, 64]
    mc = ttnn.create_sharded_memory_config(
        shape=shape, core_grid=_grid_for(device, shape), strategy=strategy, orientation=ttnn.ShardOrientation.ROW_MAJOR
    )
    ttnn_input = ttnn.from_torch(
        _torch_input(shape, dtype), device=device, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=mc
    )
    _replay(ttnn_input, memory_config=mc)


def test_sharded_tilized_memory_config_omitted(device):
    torch.manual_seed(2024)
    shape = [1, 1, 256, 512]
    mc = ttnn.create_sharded_memory_config(
        shape=shape, core_grid=ttnn.CoreGrid(y=4, x=4), strategy=ttnn.ShardStrategy.BLOCK
    )
    ttnn_input = ttnn.from_torch(
        _torch_input(shape, ttnn.bfloat16),
        device=device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=mc,
    )
    _replay(ttnn_input)


@pytest.mark.parametrize("dtype", [None, ttnn.float32], ids=["same", "to_f32"])
def test_sharded_to_dram_interleaved(device, dtype):
    """The reduce-scatter test's form, clone(x, memory_config=DRAM_MEMORY_CONFIG), on a sharded x. ttnn.clone
    refuses a sharded <-> interleaved pair (TT_FATAL "mixed sharded/interleaved layout"), so the oracle is
    x's own values; gen_clone moves the pages through TensorAccessors."""
    torch.manual_seed(2024)
    shape = [1, 1, 256, 512]
    mc = ttnn.create_sharded_memory_config(
        shape=shape, core_grid=ttnn.CoreGrid(y=4, x=4), strategy=ttnn.ShardStrategy.BLOCK
    )
    torch_input = _torch_input(shape, ttnn.bfloat16)
    ttnn_input = ttnn.from_torch(
        torch_input, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, memory_config=mc
    )
    got = gen_clone(ttnn_input, dtype=dtype, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    assert got.memory_config() == ttnn.DRAM_MEMORY_CONFIG
    assert got.dtype == (ttnn.bfloat16 if dtype is None else dtype)
    assert torch.equal(ttnn.to_torch(got).to(torch.bfloat16), torch_input)
    back = gen_clone(got, dtype=ttnn.bfloat16 if dtype is not None else None, memory_config=mc)
    assert back.memory_config() == mc
    assert torch.equal(ttnn.to_torch(back), torch_input)


# --- dtype conversion: test_clone_dtype_conversion / test_clone_sharded_dtype_conversion --------------


@pytest.mark.parametrize("fp32_dest_acc_en", [None, False, True], ids=["cfg_none", "cfg_fp16dest", "cfg_fp32dest"])
@pytest.mark.parametrize(
    "in_dtype,out_dtype", [(ttnn.bfloat16, ttnn.float32), (ttnn.float32, ttnn.bfloat16)], ids=["bf16_f32", "f32_bf16"]
)
def test_dtype_conversion_interleaved(device, in_dtype, out_dtype, fp32_dest_acc_en):
    torch.manual_seed(2024)
    shape = [1, 3, 320, 384]
    ttnn_input = ttnn.from_torch(
        _torch_input(shape, in_dtype), device=device, dtype=in_dtype, layout=ttnn.TILE_LAYOUT, memory_config=DRAM
    )
    config = (
        None
        if fp32_dest_acc_en is None
        else ttnn.init_device_compute_kernel_config(device.arch(), fp32_dest_acc_en=fp32_dest_acc_en)
    )
    _replay(ttnn_input, dtype=out_dtype, memory_config=DRAM, compute_kernel_config=config)


@pytest.mark.parametrize(
    "in_dtype,out_dtype", [(ttnn.bfloat16, ttnn.float32), (ttnn.float32, ttnn.bfloat16)], ids=["bf16_f32", "f32_bf16"]
)
def test_dtype_conversion_sharded(device, in_dtype, out_dtype):
    torch.manual_seed(2024)
    shape = [1, 1, 64 * 32, 32]
    mc = ttnn.create_sharded_memory_config(
        shape=shape,
        core_grid=_grid_for(device, shape),
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
    )
    ttnn_input = ttnn.from_torch(
        _torch_input(shape, in_dtype), device=device, dtype=in_dtype, layout=ttnn.TILE_LAYOUT, memory_config=mc
    )
    _replay(ttnn_input, dtype=out_dtype, memory_config=mc)


def test_dtype_conversion_bfloat8_b_to_l1(device):
    """test_multi_device's form: clone(x, dtype=bfloat8_b, memory_config=L1_MEMORY_CONFIG)."""
    torch.manual_seed(2024)
    ttnn_input = ttnn.from_torch(
        _torch_input([3, 97, 160], ttnn.bfloat16), device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
    )
    _replay(ttnn_input, dtype=ttnn.bfloat8_b, memory_config=ttnn.L1_MEMORY_CONFIG)


# --- sub_core_grids: test_clone_sub_core_grids ------------------------------------------------------


@pytest.mark.parametrize(
    "layout,dtype",
    [(ttnn.TILE_LAYOUT, None), (ttnn.TILE_LAYOUT, ttnn.float32), (ttnn.ROW_MAJOR_LAYOUT, None)],
    ids=["tile", "tile_to_f32", "rm"],
)
def test_sub_core_grids(device, layout, dtype):
    torch.manual_seed(2024)
    torch_input = torch.randn((3, 97, 160), dtype=torch.bfloat16)
    ttnn_input = ttnn.from_torch(torch_input, layout=layout, device=device)
    sub_core_grids = ttnn.CoreRangeSet(
        [
            ttnn.CoreRange(ttnn.CoreCoord(1, 1), ttnn.CoreCoord(2, 3)),
            ttnn.CoreRange(ttnn.CoreCoord(4, 0), ttnn.CoreCoord(4, 1)),
        ]
    )
    got = _replay(ttnn_input, exact=True, dtype=dtype, sub_core_grids=sub_core_grids)
    assert torch.equal(ttnn.to_torch(got).to(torch.bfloat16), torch_input)


def test_repeat_calls_reuse_cached_descriptors(device):
    """Second call of each new regime (cached descriptor, patched addresses / shard CBs) on new tensors."""
    torch.manual_seed(2024)
    shape = [1, 1, 64 * 32, 32]
    mc = ttnn.create_sharded_memory_config(
        shape=shape, core_grid=_grid_for(device, shape), strategy=ttnn.ShardStrategy.HEIGHT
    )
    for _ in range(2):
        for dtype in (None, ttnn.float32):
            ttnn_input = ttnn.from_torch(
                _torch_input(shape, ttnn.bfloat16),
                device=device,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                memory_config=mc,
            )
            _replay(ttnn_input, dtype=dtype)
            l1_input = ttnn.from_torch(
                _torch_input(shape, ttnn.bfloat16),
                device=device,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                memory_config=L1,
            )
            _replay(l1_input, dtype=dtype, memory_config=DRAM)

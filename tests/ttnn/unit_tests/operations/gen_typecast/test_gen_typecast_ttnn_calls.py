# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 6: gen_typecast answers every call form of ttnn's own typecast tests (no native fallback).

One case per call form of ttnn_unit_test_refusals.md (the 18 refusal reasons of run r19: argument forms, sharded /
ND-sharded / DRAM-sharded / ROW_MAJOR-sharded placements, memory_config, output_tensor, sub_core_grids, rank 5, host
tensors, and the dtype pairs int8 / uint8 / bfloat8_b sources, bfloat4_b / int8 / fp8_e4m3 destinations, int32 ->
float32, uint16 -> uint32, int32 -> int32). Each case runs ttnn.typecast and gen_typecast on the same input and compares
values, shape, padded shape, dtype, layout, memory config and storage. Before Refinement 6 every case was refused.
"""

import pytest
import torch
import ttnn

from ttnn.operations.gen_typecast import gen_typecast

TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
BF16, F32, BF8B, BF4B = ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b, ttnn.bfloat4_b
I32, U32, U16, U8, I8, FP8 = ttnn.int32, ttnn.uint32, ttnn.uint16, ttnn.uint8, ttnn.int8, ttnn.fp8_e4m3
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG
ROW, COL = ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR


def _grid(x0, y0, x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))})


def _torch_input(shape, dtype):
    torch.manual_seed(1234)
    if dtype == I8:
        return torch.randint(-128, 128, shape, dtype=torch.int8)
    if dtype == U8:
        return torch.randint(0, 256, shape, dtype=torch.uint8)
    if dtype == U16:
        return torch.randint(0, 65536, shape, dtype=torch.int32)
    if dtype == U32:
        return torch.randint(0, 2**31 - 1, shape, dtype=torch.int64)
    if dtype == I32:
        return torch.randint(-(2**30), 2**30, shape, dtype=torch.int32)
    return (torch.randn(shape) * 60).to(torch.float32)


def _make(shape, dtype, layout, mem, device, on_device=True):
    x = _torch_input(shape, dtype)
    if not on_device:
        return ttnn.from_torch(x, dtype=dtype, layout=layout)
    if dtype == FP8:  # ttnn's tests build fp8 tensors on device from bfloat16 the same way
        bf = ttnn.from_torch(x.bfloat16(), dtype=BF16, layout=layout, device=device, memory_config=mem)
        return ttnn.typecast(bf, FP8)
    return ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=mem)


def _shard_mc(layout_kind, shard_shape, grid, orientation=ROW, buffer=ttnn.BufferType.L1):
    spec = ttnn.ShardSpec(grid, shard_shape, orientation)
    return ttnn.MemoryConfig(layout_kind, buffer, spec)


def _nd_mc(shard_shape, grid, orientation=ROW):
    return ttnn.MemoryConfig(
        buffer_type=ttnn.BufferType.L1,
        nd_shard_spec=ttnn.NdShardSpec(shard_shape=shard_shape, grid=grid, orientation=orientation),
    )


H, W_, B = (
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
)

# (id, shape, in dtype, out dtype, layout, input memory config (callable or config), call form, extra kwargs)
# call forms: "pos" = (x, dtype); "kw" = (x, dtype=dtype); "three" = (x, in_dtype, out_dtype); "host" = host tensor.
CASES = [
    # memory_config keyword (314x): same placement, DRAM -> L1, L1 -> DRAM
    ("memcfg_same_dram", (1, 1, 32, 32), U32, F32, TILE, DRAM, "pos", {"memory_config": DRAM}),
    ("memcfg_dram_to_l1", (1, 1, 320, 320), BF16, I32, TILE, DRAM, "pos", {"memory_config": L1}),
    ("memcfg_l1_to_dram", (1, 1, 320, 320), F32, U8, TILE, L1, "pos", {"memory_config": DRAM}),
    ("memcfg_kw_rm_l1", (1, 1, 361, 512), BF16, F32, RM, DRAM, "kw", {"memory_config": L1}),
    ("memcfg_long_row_l1", (1, 1, 320032), BF16, I32, RM, DRAM, "kw", {"memory_config": L1}),
    # sharded inputs (248x): height / width / block, both orientations, DRAM-sharded, ROW_MAJOR-sharded, ND-sharded
    ("height_sharded", (1, 1, 128, 128), F32, I32, TILE, _shard_mc(H, (32, 128), _grid(0, 0, 3, 0)), "kw", {}),
    ("width_sharded", (1, 1, 128, 128), BF16, F32, TILE, _shard_mc(W_, (128, 32), _grid(0, 0, 3, 0)), "pos", {}),
    ("block_sharded", (1, 1, 128, 128), BF16, BF8B, TILE, _shard_mc(B, (64, 64), _grid(0, 0, 1, 1)), "pos", {}),
    (
        "block_sharded_col",
        (1, 1, 128, 128),
        BF8B,
        BF16,
        TILE,
        _shard_mc(B, (64, 64), _grid(0, 0, 1, 1), COL),
        "pos",
        {},
    ),
    ("block_sharded_8x8", (1, 1, 256, 256), F32, BF16, TILE, _shard_mc(B, (32, 32), _grid(0, 0, 7, 7)), "pos", {}),
    (
        "height_sharded_memcfg",
        (1, 1, 128, 128),
        BF16,
        F32,
        TILE,
        _shard_mc(H, (32, 128), _grid(0, 0, 3, 0)),
        "pos",
        {"memory_config": "input"},
    ),
    (
        "dram_width_sharded",
        (1, 1, 128, 128),
        F32,
        I32,
        TILE,
        _shard_mc(W_, (128, 32), _grid(0, 0, 3, 0), buffer=ttnn.BufferType.DRAM),
        "kw",
        {},
    ),
    ("rm_width_sharded", (1, 1, 64, 32), F32, I32, RM, _shard_mc(W_, (64, 8), _grid(0, 0, 3, 0)), "kw", {}),
    ("rm_height_sharded", (1, 1, 16, 1056), BF16, F32, RM, _shard_mc(H, (8, 1056), _grid(0, 0, 1, 0)), "kw", {}),
    ("nd_sharded_tile", (5, 3, 96, 160), BF16, F32, TILE, _nd_mc([3, 2, 64, 96], _grid(0, 0, 1, 1)), "kw", {}),
    ("nd_sharded_rm_uneven", (5, 4, 160, 160), I8, I32, RM, _nd_mc([2, 3, 64, 64], _grid(0, 0, 2, 2), COL), "kw", {}),
    # float32 -> bfloat8_b (73x)
    ("f32_to_bf8b", (1, 1, 320, 320), F32, BF8B, TILE, DRAM, "pos", {}),
    # bfloat4_b destination (72x), incl. the sub_core_grids large-tensor form
    ("bf16_to_bf4b", (1, 1, 32, 32), BF16, BF4B, TILE, DRAM, "pos", {}),
    ("u16_to_bf4b", (1, 1, 320, 320), U16, BF4B, TILE, L1, "pos", {"memory_config": DRAM}),
    ("i32_to_bf4b", (1, 1, 32, 32), I32, BF4B, TILE, DRAM, "pos", {}),
    ("bf4b_to_bf8b", (1, 1, 32, 32), BF4B, BF8B, TILE, DRAM, "pos", {}),
    # int8 source (55x) / destination (10x), TILE and ROW_MAJOR
    ("i8_to_i32", (16, 16), I8, I32, TILE, DRAM, "pos", {}),
    ("i8_to_bf16", (16, 16), I8, BF16, TILE, DRAM, "pos", {}),
    ("i8_to_u8_rm", (256,), I8, U8, RM, DRAM, "pos", {}),
    ("i8_to_f32_rm", (256,), I8, F32, RM, DRAM, "pos", {"memory_config": DRAM}),
    ("i8_to_bf8b", (1, 1, 32, 32), I8, BF8B, TILE, DRAM, "pos", {}),
    ("f32_to_i8", (1, 1, 38, 32), F32, I8, TILE, DRAM, "pos", {}),
    ("i32_to_i8", (1, 1, 32, 32), I32, I8, TILE, DRAM, "pos", {}),
    ("u16_to_i8_rm", (1, 1, 32, 32), U16, I8, RM, DRAM, "pos", {}),
    # sub_core_grids (54x)
    (
        "sub_core_grids_u16_u32",
        (1, 2, 32, 960),
        U16,
        U32,
        TILE,
        DRAM,
        "pos",
        {
            "memory_config": DRAM,
            "sub_core_grids": ttnn.CoreRangeSet(
                {
                    ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 6)),
                    ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 6)),
                }
            ),
        },
    ),
    (
        "sub_core_grids_bf16_bf4b",
        (1, 1, 1024, 2048),
        BF16,
        BF4B,
        TILE,
        DRAM,
        "pos",
        {"memory_config": DRAM, "sub_core_grids": _grid(0, 0, 0, 6)},
    ),
    # bfloat8_b source (29x)
    ("bf8b_to_bf16", (1024, 1024), BF8B, BF16, TILE, DRAM, "pos", {}),
    ("bf8b_to_u16", (1, 1, 32, 32), BF8B, U16, TILE, DRAM, "pos", {}),
    # (input_dtype, output_dtype) positional form (14x)
    ("three_args", (1, 1, 32, 32), F32, U8, TILE, DRAM, "three", {}),
    ("three_args_memcfg", (1, 1, 32, 32), BF16, BF8B, TILE, DRAM, "three", {"memory_config": L1}),
    # int32 -> float32 (12x), uint16 -> uint32 (2x), int32 -> int32 (1x)
    ("i32_to_f32", (1, 1, 320, 320), I32, F32, TILE, DRAM, "pos", {}),
    ("u16_to_u32", (1, 17, 32, 32), U16, U32, TILE, DRAM, "pos", {}),
    ("i32_to_i32", (1, 1, 64, 64), I32, I32, TILE, DRAM, "pos", {}),
    # host tensors (9x)
    ("host_tile", (1, 1, 128, 128), BF16, F32, TILE, None, "host", {}),
    ("host_rm_u8", (32, 2048), F32, U8, RM, None, "host", {}),
    # uint8 source (8x)
    ("u8_to_bf16", (16, 16), U8, BF16, TILE, DRAM, "pos", {}),
    ("u8_to_u32_rm", (1, 1, 32, 32), U8, U32, RM, DRAM, "pos", {}),
    # rank 5 (7x)
    ("rank5_rm", (1, 3, 9, 120, 104), BF16, U8, RM, DRAM, "pos", {}),
    ("rank5_tile", (2, 1, 3, 40, 64), BF16, F32, TILE, DRAM, "pos", {}),
    # output_tensor (1x)
    ("output_tensor", (1, 1, 64, 64), BF16, F32, TILE, DRAM, "pos", {"output_tensor": True}),
    # fp8_e4m3 destination / source (1x each): ROW_MAJOR (fp8 has no TILE form)
    ("bf16_to_fp8", (1, 1, 32, 64), BF16, FP8, RM, DRAM, "pos", {}),
    ("bf16_to_fp8_sharded", (1, 1, 32, 64), BF16, FP8, RM, _shard_mc(H, (32, 64), _grid(0, 0, 0, 0)), "pos", {}),
    ("fp8_to_bf16", (1, 1, 32, 64), FP8, BF16, RM, DRAM, "pos", {}),
]


def _call(fn, x, in_dtype, out_dtype, form, kwargs):
    if form == "three":
        return fn(x, in_dtype, out_dtype, **kwargs)
    if form == "kw":
        return fn(x, dtype=out_dtype, **kwargs)
    return fn(x, out_dtype, **kwargs)


def _readback(t):
    # fp8_e4m3 has no torch conversion: read it back through bfloat16 (exact), as ttnn's own fp8 tests do.
    if t.dtype == FP8:
        return ttnn.to_torch(ttnn.typecast(t, BF16))
    return ttnn.to_torch(t)


def _tolerance(in_dtype, out_dtype):
    """(rtol, atol) between the two ops' outputs. Integer and bit-identical outputs: exact. Float outputs: ttnn's own
    test tolerances (int32 -> bf16 rounds once in the stock LLK and twice (exactly as torch) here; block floats may
    pick a different rounding of a shared exponent)."""
    if out_dtype in (I32, U32, U16, U8, I8):
        return 0.0, 0.0
    if out_dtype == BF4B:
        return 0.13, 0.5
    if out_dtype in (BF8B, FP8):
        return 0.07, 0.1
    if out_dtype == BF16:
        return 2**-7, 1e-6
    return 0.0, 0.0


@pytest.mark.parametrize(
    "shape,in_dtype,out_dtype,layout,mem,form,kwargs", [pytest.param(*c[1:], id=c[0]) for c in CASES]
)
def test_gen_typecast_matches_ttnn_typecast(device, shape, in_dtype, out_dtype, layout, mem, form, kwargs):
    x = _make(shape, in_dtype, layout, mem, device, on_device=form != "host")
    kwargs = dict(kwargs)
    if kwargs.get("memory_config") == "input":
        kwargs["memory_config"] = x.memory_config()
    expect_kwargs, ours_kwargs = dict(kwargs), dict(kwargs)
    if kwargs.pop("output_tensor", None):
        expect_kwargs["output_tensor"] = ttnn.allocate_tensor_on_device(x.shape, out_dtype, layout, device, DRAM)
        ours_kwargs["output_tensor"] = ttnn.allocate_tensor_on_device(x.shape, out_dtype, layout, device, DRAM)

    expected = _call(ttnn.typecast, x, in_dtype, out_dtype, form, expect_kwargs)
    want_meta = (
        expected.storage_type(),
        expected.dtype,
        expected.layout,
        tuple(expected.shape),
        tuple(expected.padded_shape),
        expected.memory_config() if expected.storage_type() == ttnn.StorageType.DEVICE else None,
    )
    want = _readback(expected)
    if want_meta[0] == ttnn.StorageType.DEVICE:
        ttnn.deallocate(expected)  # an L1 output of a long row fills most of a bank: free it before our call

    ours = _call(gen_typecast, x, in_dtype, out_dtype, form, ours_kwargs)

    if "output_tensor" in ours_kwargs:
        assert ours.buffer_address() == ours_kwargs["output_tensor"].buffer_address()
    got_meta = (
        ours.storage_type(),
        ours.dtype,
        ours.layout,
        tuple(ours.shape),
        tuple(ours.padded_shape),
        ours.memory_config() if ours.storage_type() == ttnn.StorageType.DEVICE else None,
    )
    assert got_meta == want_meta
    assert got_meta[1] == out_dtype

    got = _readback(ours)
    rtol, atol = _tolerance(in_dtype, out_dtype)
    if rtol == 0.0 and atol == 0.0:
        assert torch.equal(got, want), f"max |diff| = {(got.double() - want.double()).abs().max()}"
    else:
        ok = torch.isclose(got.double(), want.double(), rtol=rtol, atol=atol) | (got.isnan() & want.isnan())
        assert ok.all(), f"{(~ok).sum()} values differ; max |diff| = {(got.double() - want.double()).abs().max()}"


# Regime selection of the new placements (host-checkable, last_plan["regime"]).
def test_gen_typecast_regimes_of_new_placements(device):
    import importlib

    op = importlib.import_module("ttnn.operations.gen_typecast.gen_typecast")
    shard = _make((1, 1, 128, 128), BF16, TILE, _shard_mc(B, (64, 64), _grid(0, 0, 1, 1)), device)
    gen_typecast(shard, F32)
    assert op.last_plan["regime"] == "shard_resident"  # zero-copy on the resident shard: no NoC traffic
    rm_shard = _make((1, 1, 64, 32), F32, RM, _shard_mc(W_, (64, 8), _grid(0, 0, 3, 0)), device)
    gen_typecast(rm_shard, I32)
    assert op.last_plan["regime"] == "rm_page_stream"
    x = _make((1, 1, 256, 256), BF16, TILE, DRAM, device)
    gen_typecast(x, F32, sub_core_grids=_grid(0, 0, 0, 6))
    assert op.last_plan["regime"] == "tile_stream" and op.last_plan["num_cores"] == 7
    long_row = _make((1, 1, 320032), BF16, RM, DRAM, device)
    gen_typecast(long_row, I32)
    assert op.last_plan["regime"] == "rm_page_stream" and op.last_plan["chunks_per_page"] > 1

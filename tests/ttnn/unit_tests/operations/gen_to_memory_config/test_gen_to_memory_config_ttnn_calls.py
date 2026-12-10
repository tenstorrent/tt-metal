# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Refinement 7: gen_to_memory_config answers every call form ttnn's own unit tests make to ttnn.to_memory_config.

Each case replays one call form of ttnn_unit_test_refusals.md (the 18 reasons the op used to refuse: ROW_MAJOR,
column-major shards on either side, float32 / uint16 / uint8 / fp8_e4m3, ND shards on either side, a preallocated
output_tensor, a dtype conversion, rank 5-8), plus the neighbouring forms of the same ttnn tests (uneven and
unaligned ROW_MAJOR shards, DRAM ND shards, legacy <-> ND). Every case runs ttnn.to_memory_config on the same input
and requires the same result: values (bit-exact), shape, padded shape, dtype, layout and memory config.
"""

import pytest
import torch
import ttnn

from ttnn.operations.gen_to_memory_config import gen_to_memory_config

L1, DRAM = ttnn.BufferType.L1, ttnn.BufferType.DRAM
RM, TILE = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
ROW, COL = ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardOrientation.COL_MAJOR
HS, WS, BS = (
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
)


def _grid(x0, y0, x1, y1):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))])


def interleaved(buffer=DRAM):
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, buffer)


def legacy(scheme, grid, shard_shape, orientation=ROW, buffer=L1):
    return ttnn.MemoryConfig(scheme, buffer, ttnn.ShardSpec(_grid(*grid), shard_shape, orientation))


def nd(shard_shape, grid, orientation=ROW, buffer=L1):
    return ttnn.MemoryConfig(buffer, ttnn.NdShardSpec(ttnn.Shape(shard_shape), _grid(*grid), orientation=orientation))


def _torch_input(shape, dtype):
    torch.manual_seed(0)
    if dtype in (ttnn.uint32, ttnn.int32):
        return torch.randint(0, 1000, shape, dtype=torch.int32)
    if dtype == ttnn.uint16:
        return torch.randint(0, 1000, shape, dtype=torch.int16)
    if dtype == ttnn.uint8:
        return torch.randint(0, 200, shape, dtype=torch.uint8)
    if dtype == ttnn.float32:
        return torch.randn(shape, dtype=torch.float32)
    return torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)


def _make(device, shape, dtype, layout, memory_config):
    return ttnn.from_torch(_torch_input(shape, dtype), dtype=dtype, layout=layout, device=device, memory_config=memory_config)


def _result(tensor):
    """Everything compared with ttnn's result: spec, placement and the values read back."""
    return {
        "shape": tuple(tensor.shape),
        "padded_shape": tuple(tensor.padded_shape),
        "dtype": tensor.dtype,
        "layout": tensor.layout,
        "memory_config": tensor.memory_config(),
        "values": ttnn.to_torch(tensor),
    }


def _same(ours, native, exact=True):
    ours = ours if isinstance(ours, dict) else _result(ours)
    native = native if isinstance(native, dict) else _result(native)
    for what in ("shape", "padded_shape", "dtype", "layout", "memory_config"):
        assert ours[what] == native[what], f"{what}: {ours[what]} vs {native[what]}"
    a, b = ours["values"], native["values"]
    if exact:
        assert torch.equal(a, b), f"max diff {(a.float() - b.float()).abs().max()}"
    else:
        assert torch.allclose(a.float(), b.float(), rtol=0.02, atol=0.02), f"max diff {(a.float() - b.float()).abs().max()}"


# (id, shape, dtype, layout, input memory config, target memory config)
CASES = [
    # layout=ROW_MAJOR (1294x): the sample is an int32 [1,1,1,16] height shard on one core
    ("rm_int32_hs_to_dram", [1, 1, 1, 16], ttnn.int32, RM, legacy(HS, (0, 0, 0, 0), (1, 16)), interleaved()),
    ("rm_bf16_dram_to_ws_even", [1, 1, 64, 128], ttnn.bfloat16, RM, interleaved(), legacy(WS, (0, 0, 1, 0), (64, 64))),
    ("rm_bf16_dram_to_ws_uneven", [1, 1, 64, 100], ttnn.bfloat16, RM, interleaved(), legacy(WS, (0, 0, 1, 0), (64, 64))),
    ("rm_bf16_ws25_to_l1", [1, 1, 64, 100], ttnn.bfloat16, RM, legacy(WS, (0, 0, 3, 0), (64, 25)), interleaved(L1)),
    ("rm_bf16_l1_to_bs", [1, 1, 64, 100], ttnn.bfloat16, RM, interleaved(L1), legacy(BS, (0, 0, 1, 1), (32, 64))),
    ("rm_bf16_hs_odd_to_dram", [1, 1, 64, 100], ttnn.bfloat16, RM, legacy(HS, (0, 0, 2, 0), (24, 100)), interleaved()),
    ("rm_bf16_ws_to_hs", [2, 3, 32, 96], ttnn.bfloat16, RM, legacy(WS, (0, 0, 2, 0), (192, 32)), legacy(HS, (0, 0, 2, 1), (32, 96))),
    ("rm_bf16_l1_to_dram", [1, 8, 33, 70], ttnn.bfloat16, RM, interleaved(L1), interleaved()),
    ("rm_uint16_dram_to_l1", [9, 32, 768], ttnn.uint16, RM, interleaved(), interleaved(L1)),
    ("rm_f32_dram_to_ws", [1, 1, 32, 256], ttnn.float32, RM, interleaved(), legacy(WS, (0, 0, 3, 0), (32, 64))),
    ("rm_rank1", [128], ttnn.int32, RM, interleaved(), interleaved(L1)),
    # shard orientation COL_MAJOR, target (336x) and input (168x): Stable-Diffusion block shard [1024, 64] on 8x5
    ("col_major_target", [1, 1, 8192, 320], ttnn.bfloat16, TILE, interleaved(L1), legacy(BS, (0, 0, 7, 4), (1024, 64), COL)),
    ("col_major_input", [1, 1, 8192, 320], ttnn.bfloat16, TILE, legacy(BS, (0, 0, 7, 4), (1024, 64), COL), interleaved(L1)),
    ("col_major_rm_hs", [1, 1, 128, 64], ttnn.bfloat16, RM, interleaved(), legacy(HS, (0, 0, 1, 1), (32, 64), COL)),
    # dtype=FLOAT32 (234x), UINT16 (40x), UINT8 (11x), FP8_E4M3 (1x)
    ("f32_tile_dram_to_l1", [1, 1, 64, 96], ttnn.float32, TILE, interleaved(), interleaved(L1)),
    ("f32_rm_hs", [1, 1, 1, 16], ttnn.float32, RM, legacy(HS, (0, 0, 0, 0), (1, 16)), interleaved()),
    ("uint16_tile_hs", [1, 4, 64, 128], ttnn.uint16, TILE, interleaved(), legacy(HS, (0, 2, 3, 3), (32, 128))),
    ("uint8_tile_hs", [1, 4, 64, 128], ttnn.uint8, TILE, interleaved(), legacy(HS, (0, 2, 3, 3), (32, 128))),
    # ND sharded target (66x) and input (26x)
    ("nd_target_tile_dram", [1, 1, 928, 1024], ttnn.bfloat16, TILE, interleaved(), nd([1024, 64], (0, 0, 7, 0), buffer=DRAM)),
    ("nd_target_rm_l1", [3, 5, 160, 96], ttnn.bfloat16, RM, interleaved(), nd([2, 3, 96, 64], (0, 0, 3, 0))),
    ("nd_target_tile_uneven_col", [3, 5, 160, 96], ttnn.bfloat16, TILE, interleaved(), nd([2, 3, 96, 64], (0, 0, 5, 0), COL)),
    ("nd_input_tile", [4, 64, 128], ttnn.bfloat16, TILE, nd([2, 32, 64], (0, 0, 7, 0)), interleaved(L1)),
    ("nd_rm_shard20", [6, 8, 64], ttnn.bfloat16, RM, interleaved(), nd([4, 3, 20], (0, 0, 2, 0))),
    ("nd_to_nd_rm", [4, 64, 96], ttnn.bfloat16, RM, nd([2, 32, 64], (0, 0, 3, 0)), nd([1, 64, 32], (0, 0, 3, 1), COL)),
    ("legacy_to_nd_tile", [1, 2, 64, 128], ttnn.bfloat16, TILE, legacy(HS, (0, 0, 3, 0), (32, 128)), nd([1, 1, 64, 64], (0, 0, 3, 0))),
    ("nd_to_legacy_tile_bf8", [2, 64, 128], ttnn.bfloat8_b, TILE, nd([1, 64, 64], (0, 0, 3, 0)), legacy(WS, (0, 0, 3, 0), (128, 32))),
    ("rm_dram_nd_intra_row", [1, 3, 3 * 48 * 128], ttnn.bfloat16, RM, interleaved(), nd([1, 3, 64], (0, 0, 7, 0), buffer=DRAM)),
    # pages larger than the L1 slot budget move in pieces (ttnn's *_large_row tests)
    ("rm_large_row_to_nd_dram", [8, 229376], ttnn.bfloat16, RM, interleaved(), nd([32, 131072], (0, 0, 7, 0), buffer=DRAM)),
    ("rm_large_row_dram_to_l1", [2, 200000], ttnn.bfloat16, RM, interleaved(), interleaved(L1)),
    # rank 5-8 (16x, 4x, 4x, 4x): interleaved DRAM -> DRAM of the same placement kind (smaller copies of the shapes)
    ("rank5", [4, 2, 8, 64, 16], ttnn.bfloat16, TILE, interleaved(), interleaved(L1)),
    ("rank6", [1, 2, 2, 4, 16, 64], ttnn.bfloat16, TILE, interleaved(L1), interleaved()),
    ("rank7", [1, 1, 2, 4, 16, 8, 32], ttnn.bfloat16, RM, interleaved(), interleaved(L1)),
    ("rank8", [1, 1, 1, 2, 4, 16, 8, 64], ttnn.bfloat16, TILE, interleaved(), interleaved(L1)),
]


def _ids(cases):
    return [c[0] for c in cases]


def _fits(device, *configs):
    grid = device.compute_with_storage_grid_size()
    for mc in configs:
        spec = None
        if mc.memory_layout == ttnn.TensorMemoryLayout.ND_SHARDED:
            spec = mc.nd_shard_spec
        elif mc.is_sharded():
            spec = mc.shard_spec
        if spec is not None and mc.buffer_type == L1:
            for r in spec.grid.ranges():
                if r.end.x >= grid.x or r.end.y >= grid.y:
                    return False
    return True


@pytest.mark.parametrize("case_id,shape,dtype,layout,in_config,out_config", CASES, ids=_ids(CASES))
def test_call_form_matches_native(device, case_id, shape, dtype, layout, in_config, out_config):
    if not _fits(device, in_config, out_config):
        pytest.skip("shard grid does not fit this device's worker grid")
    tt_input = _make(device, shape, dtype, layout, in_config)
    ours = gen_to_memory_config(tt_input, out_config)
    ours_result = _result(ours)
    assert torch.equal(ours_result["values"], ttnn.to_torch(tt_input))
    ttnn.deallocate(ours)  # large L1 outputs: ttnn's own program must find the L1 it had before our call
    _same(ours_result, ttnn.to_memory_config(tt_input, out_config))


@pytest.mark.skipif(not hasattr(ttnn, "fp8_e4m3"), reason="no fp8_e4m3 in this ttnn")
def test_fp8_rm_to_nd_dram(device):
    # The FP8_E4M3 refusal sample: [2, 1, 128, 656] ROW_MAJOR DRAM interleaved -> DRAM ND shard [1, 1, 128, 656].
    torch.manual_seed(0)
    torch_input = torch.randn([2, 1, 128, 656], dtype=torch.float32)
    try:
        tt_input = ttnn.from_torch(torch_input, dtype=ttnn.fp8_e4m3, layout=RM, device=device)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"ttnn cannot build an fp8_e4m3 ROW_MAJOR tensor here: {exc}")
    out_config = nd([1, 1, 128, 656], (0, 0, 1, 0), buffer=DRAM)
    ours = gen_to_memory_config(tt_input, memory_config=out_config)
    native = ttnn.to_memory_config(tt_input, memory_config=out_config)
    # fp8_e4m3 has no to_torch: compare the specs, then the bytes viewed as uint8 through a host round trip of
    # both outputs placed back DRAM interleaved by ttnn.
    for what in ("shape", "padded_shape"):
        assert tuple(getattr(ours, what)) == tuple(getattr(native, what))
    assert ours.dtype == native.dtype and ours.layout == native.layout
    assert ours.memory_config() == native.memory_config()
    back_ours = ttnn.to_memory_config(ours, ttnn.DRAM_MEMORY_CONFIG)
    back_native = ttnn.to_memory_config(native, ttnn.DRAM_MEMORY_CONFIG)
    try:
        a = ttnn.to_torch(ttnn.typecast(back_ours, ttnn.bfloat16))
        b = ttnn.to_torch(ttnn.typecast(back_native, ttnn.bfloat16))
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no device read-back of fp8_e4m3 here (specs matched): {exc}")
    assert torch.equal(a, b)


# output_tensor (37x): ttnn's int/uint16 tests write into a preallocated tensor of the same placement.
OUTPUT_TENSOR_CASES = [
    ("uint32_tile_same_dram", [1, 1, 32, 256], ttnn.uint32, TILE, interleaved(), interleaved()),
    ("int32_rm_same_dram", [9, 32, 768], ttnn.int32, RM, interleaved(), interleaved()),
    ("uint16_rm_rank1", [128], ttnn.uint16, RM, interleaved(), interleaved()),
    ("bf16_tile_dram_to_bs", [128, 64], ttnn.bfloat16, TILE, interleaved(), legacy(BS, (0, 0, 1, 1), (64, 32))),
    ("uint32_rm_dram_to_hs", [128, 64], ttnn.uint32, RM, interleaved(), legacy(HS, (0, 0, 3, 0), (32, 64))),
    ("bf16_rm_ws25_same", [1, 1, 64, 100], ttnn.bfloat16, RM, legacy(WS, (0, 0, 3, 0), (64, 25)), legacy(WS, (0, 0, 3, 0), (64, 25))),
    ("bf16_rm_nd_to_dram", [1, 3, 3 * 48 * 128], ttnn.bfloat16, RM, nd([1, 3, 64], (0, 0, 7, 0), buffer=DRAM), interleaved()),
]


@pytest.mark.parametrize(
    "case_id,shape,dtype,layout,in_config,out_config", OUTPUT_TENSOR_CASES, ids=_ids(OUTPUT_TENSOR_CASES)
)
def test_output_tensor_matches_native(device, case_id, shape, dtype, layout, in_config, out_config):
    if not _fits(device, in_config, out_config):
        pytest.skip("shard grid does not fit this device's worker grid")
    tt_input = _make(device, shape, dtype, layout, in_config)
    ours_out = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, layout, device, out_config)
    native_out = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, layout, device, out_config)
    ours = gen_to_memory_config(tt_input, out_config, output_tensor=ours_out)
    native = ttnn.to_memory_config(tt_input, out_config, output_tensor=native_out)
    assert ours.buffer_address() == ours_out.buffer_address()
    _same(ours_out, native_out)
    _same(ours, native)
    assert torch.equal(ttnn.to_torch(ours_out), ttnn.to_torch(tt_input))


# dtype conversion (4 x 34x): TILE, interleaved <-> ND / legacy shards, bf16 <-> f32, bf16 <-> bf8b.
CONVERSIONS = [
    (ttnn.bfloat16, ttnn.float32),
    (ttnn.float32, ttnn.bfloat16),
    (ttnn.bfloat16, ttnn.bfloat8_b),
    (ttnn.bfloat8_b, ttnn.bfloat16),
]
CONVERSION_PLACEMENTS = [
    ("dram_to_nd", [1, 32, 64], interleaved(), nd([1, 32, 64], (0, 0, 0, 0))),
    ("dram_to_nd_col", [4, 64, 64], interleaved(), nd([2, 32, 64], (0, 0, 3, 0), COL)),
    ("nd_to_l1", [3, 5, 160, 96], nd([2, 3, 96, 64], (0, 0, 5, 0)), interleaved(L1)),
    ("ws_to_l1", [1, 1, 64, 256], legacy(WS, (0, 0, 3, 0), (64, 64)), interleaved(L1)),
]


@pytest.mark.parametrize("in_dtype,out_dtype", CONVERSIONS, ids=lambda d: str(d).split(".")[-1])
@pytest.mark.parametrize(
    "case_id,shape,in_config,out_config", CONVERSION_PLACEMENTS, ids=_ids(CONVERSION_PLACEMENTS)
)
def test_dtype_conversion_matches_native(device, case_id, shape, in_config, out_config, in_dtype, out_dtype):
    tt_input = _make(device, shape, in_dtype, TILE, in_config)
    ours = gen_to_memory_config(tt_input, memory_config=out_config, dtype=out_dtype)
    native = ttnn.to_memory_config(tt_input, memory_config=out_config, dtype=out_dtype)
    _same(ours, native, exact=True)


def test_dtype_with_equal_placement_returns_input(device):
    # ttnn returns its input, dtype unchanged, when the target placement equals the input's.
    tt_input = _make(device, [1, 32, 64], ttnn.bfloat16, TILE, interleaved())
    ours = gen_to_memory_config(tt_input, interleaved(), dtype=ttnn.float32)
    native = ttnn.to_memory_config(tt_input, interleaved(), dtype=ttnn.float32)
    assert ours.buffer_address() == tt_input.buffer_address() == native.buffer_address()
    assert ours.dtype == native.dtype == ttnn.bfloat16


def test_general_program_cache_hit(device):
    # The second call with new data reuses the program (ttnn's override_runtime_arguments tests).
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    out_config = nd([4, 3, 20], (0, 0, 2, 0))
    outputs = []
    for seed in (0, 42):
        torch.manual_seed(seed)
        torch_input = torch.randn([6, 8, 64], dtype=torch.bfloat16)
        tt_input = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=RM, device=device)
        out = gen_to_memory_config(tt_input, memory_config=out_config)
        assert torch.equal(ttnn.to_torch(out), torch_input)
        outputs.append(ttnn.to_torch(out))
    assert device.num_program_cache_entries() == 1
    assert not torch.equal(outputs[0], outputs[1])

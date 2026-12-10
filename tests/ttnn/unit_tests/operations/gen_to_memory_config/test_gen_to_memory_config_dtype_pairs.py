# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Refinement 8: gen_to_memory_config answers every dtype conversion ttnn.to_memory_config answers.

Black-box survey of ttnn.to_memory_config(dtype=...) (public API only):
  - TILE: every ordered pair of bfloat16, bfloat8_b, bfloat4_b, float32, uint32, int32, uint16, uint8 (56 pairs) is
    answered, each by ttnn's copy program (graph capture: CopyDeviceOperation, never a typecast) - a plain format
    change, unpack(input format) -> pack(target format). Integer <-> float pairs therefore reinterpret through the
    unpacker / packer rather than convert numerically; this op reproduces those bits.
  - ROW_MAJOR: every conversion is refused (TT_FATAL); bfloat8_b / bfloat4_b need TILE.
  - fp8_e4m3 exists only in ROW_MAJOR, so it has no conversion.
The grid replays pairs x memory placements against ttnn.to_memory_config and requires the same dtype, layout,
memory config, shape, padded shape and bit-equal values.
"""

import pytest
import torch
import ttnn

from ttnn.operations.gen_to_memory_config import gen_to_memory_config

L1, DRAM = ttnn.BufferType.L1, ttnn.BufferType.DRAM
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
HS, WS, BS = (
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
)

DTYPES = [
    ttnn.bfloat16,
    ttnn.bfloat8_b,
    ttnn.bfloat4_b,
    ttnn.float32,
    ttnn.uint32,
    ttnn.int32,
    ttnn.uint16,
    ttnn.uint8,
]
INT_DTYPES = [ttnn.uint32, ttnn.int32, ttnn.uint16, ttnn.uint8]
PAIRS = [(s, d) for s in DTYPES for d in DTYPES if s != d]


def _grid(x0, y0, x1, y1):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))])


def interleaved(buffer=DRAM):
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, buffer)


def legacy(scheme, grid, shard_shape, buffer=L1):
    return ttnn.MemoryConfig(scheme, buffer, ttnn.ShardSpec(_grid(*grid), shard_shape, ttnn.ShardOrientation.ROW_MAJOR))


def nd(shard_shape, grid, buffer=L1):
    return ttnn.MemoryConfig(buffer, ttnn.NdShardSpec(ttnn.Shape(shard_shape), _grid(*grid)))


def _torch_input(shape, dtype, seed=0):
    """Full-range values, so integer -> float reinterpretations and the int32 sign are exercised."""
    torch.manual_seed(seed)
    if dtype == ttnn.int32:
        return torch.randint(-(2**31), 2**31 - 1, shape, dtype=torch.int32)
    if dtype == ttnn.uint32:
        return torch.randint(0, 2**31 - 1, shape, dtype=torch.int32)
    if dtype == ttnn.uint16:
        return torch.randint(0, 2**16 - 1, shape, dtype=torch.int32)
    if dtype == ttnn.uint8:
        return torch.randint(0, 255, shape, dtype=torch.uint8)
    if dtype == ttnn.float32:
        return torch.randn(shape, dtype=torch.float32) * 1000
    return (torch.randn(shape, dtype=torch.float32) * 1000).to(torch.bfloat16)


def _bits(tensor):
    """The values read back as raw integers (NaN-safe bit equality)."""
    values = ttnn.to_torch(tensor).contiguous()
    view = {torch.float32: torch.int32, torch.bfloat16: torch.int16, torch.float16: torch.int16}.get(values.dtype)
    return values.view(view) if view is not None else values


def _check(tt_input, out_config, out_dtype):
    native = ttnn.to_memory_config(tt_input, out_config, dtype=out_dtype)
    ours = gen_to_memory_config(tt_input, out_config, dtype=out_dtype)
    for what in ("dtype", "layout", "shape", "padded_shape"):
        assert getattr(ours, what) == getattr(native, what), what
    assert ours.memory_config() == native.memory_config()
    a, b = _bits(ours), _bits(native)
    assert a.dtype == b.dtype and torch.equal(a, b), f"{int((a != b).sum())} of {a.numel()} values differ"


def _id(value):
    return str(value).split(".")[-1]


# The grid's sample call: to_memory_config(int32 [32, 64] TILE DRAM, L1_MEMORY_CONFIG, dtype=bfloat16), every pair.
@pytest.mark.parametrize("in_dtype,out_dtype", PAIRS, ids=lambda d: _id(d))
def test_every_pair_dram_to_l1(device, in_dtype, out_dtype):
    tt_input = ttnn.from_torch(
        _torch_input([32, 64], in_dtype), dtype=in_dtype, layout=TILE, device=device, memory_config=interleaved()
    )
    _check(tt_input, ttnn.L1_MEMORY_CONFIG, out_dtype)


# (id, shape, input memory config, target memory config): ranks 1-5, unaligned H, DRAM / L1, legacy and ND shards
# on either side.
PLACEMENTS = [
    ("rank1_l1_to_dram", [96], interleaved(L1), interleaved()),
    ("rank3_h_unaligned_dram_to_l1", [3, 40, 64], interleaved(), interleaved(L1)),
    ("rank4_dram_to_hs", [1, 2, 64, 96], interleaved(), legacy(HS, (0, 0, 3, 0), (32, 96))),
    ("rank4_ws_to_dram", [1, 1, 64, 256], legacy(WS, (0, 0, 3, 0), (64, 64)), interleaved()),
    ("rank4_l1_to_bs", [1, 1, 64, 128], interleaved(L1), legacy(BS, (0, 0, 1, 1), (32, 64))),
    ("rank5_dram_to_nd", [2, 1, 3, 32, 64], interleaved(), nd([1, 1, 3, 32, 64], (0, 0, 1, 0))),
    # Several pages per core, ragged blocks: the bank-local walk into L1, the contiguous one into DRAM, and a shard
    # owner walking 2 x 4 tiles.
    ("multiblock_dram_to_l1", [512, 1024], interleaved(), interleaved(L1)),
    ("multiblock_l1_to_dram", [512, 1024], interleaved(L1), interleaved()),
    ("multiblock_dram_to_hs", [1, 1, 512, 128], interleaved(), legacy(HS, (0, 0, 7, 0), (64, 128))),
]


@pytest.mark.parametrize("out_dtype", [ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b], ids=_id)
@pytest.mark.parametrize("in_dtype", INT_DTYPES, ids=_id)
@pytest.mark.parametrize("case_id,shape,in_config,out_config", PLACEMENTS, ids=[p[0] for p in PLACEMENTS])
def test_int_to_float_placements(device, case_id, shape, in_config, out_config, in_dtype, out_dtype):
    tt_input = ttnn.from_torch(
        _torch_input(shape, in_dtype), dtype=in_dtype, layout=TILE, device=device, memory_config=in_config
    )
    _check(tt_input, out_config, out_dtype)


@pytest.mark.parametrize("in_dtype,out_dtype", [(ttnn.bfloat16, ttnn.int32), (ttnn.float32, ttnn.uint16)], ids=_id)
@pytest.mark.parametrize("case_id,shape,in_config,out_config", PLACEMENTS[2:], ids=[p[0] for p in PLACEMENTS[2:]])
def test_float_to_int_placements(device, case_id, shape, in_config, out_config, in_dtype, out_dtype):
    tt_input = ttnn.from_torch(
        _torch_input(shape, in_dtype), dtype=in_dtype, layout=TILE, device=device, memory_config=in_config
    )
    _check(tt_input, out_config, out_dtype)


@pytest.mark.parametrize("in_dtype,out_dtype", [(ttnn.int32, ttnn.bfloat16), (ttnn.bfloat16, ttnn.uint32)], ids=_id)
def test_row_major_conversion_refused_like_ttnn(device, expect_error, in_dtype, out_dtype):
    tt_input = ttnn.from_torch(
        _torch_input([32, 64], in_dtype), dtype=in_dtype, layout=RM, device=device, memory_config=interleaved()
    )
    with expect_error(RuntimeError, "TT_FATAL"):
        ttnn.to_memory_config(tt_input, ttnn.L1_MEMORY_CONFIG, dtype=out_dtype)
    with expect_error(Exception, "a dtype conversion needs TILE layout"):
        gen_to_memory_config(tt_input, ttnn.L1_MEMORY_CONFIG, dtype=out_dtype)


def test_conversion_program_cache_hit(device):
    # A repeated conversion reuses the cached descriptor (patch_addresses skips the compute kernel, which has no
    # address args) and reads this call's data.
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    for seed in (0, 1, 2):
        tt_input = ttnn.from_torch(
            _torch_input([64, 96], ttnn.int32, seed),
            dtype=ttnn.int32,
            layout=TILE,
            device=device,
            memory_config=interleaved(),
        )
        _check(tt_input, ttnn.L1_MEMORY_CONFIG, ttnn.bfloat16)
    assert device.num_program_cache_entries() == 2  # ours + ttnn's copy program

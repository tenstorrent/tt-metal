# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 3: g6_tilize_with_zero_padding answers every ttnn.tilize_with_zero_padding call itself.

Each case runs the same input through ttnn.tilize_with_zero_padding (stock, called as a black box) and
through g6_tilize_with_zero_padding, then compares logical shape, padded shape, dtype, layout, memory
config and every bit of the padded payload. Where stock raises, the op must raise the same kind of
error. Part 1 replays the first call form of each row of ttnn_unit_test_refusals.md; part 2 is a
systematic grid over the native op's documented forms (signature
`(input_tensor, *, memory_config=None, output_dtype=None, use_multicore=True, sub_core_grids=None)`,
dtypes bf16/fp32/int32/uint32/uint16, ranks 1..5, W/H tails, DRAM/L1, interleaved/sharded,
TILE input, zero volume).

Documented deviations (not stock's result, on purpose):
- rank-4 call without keyword arguments: logical shape = padded shape (the original g6 contract the
  golden suite grades); values and padded shape still equal stock's.
- bf16 NaN / -0 / subnormal: the op keeps the bits (golden "special_bits"); stock canonicalizes them.
  The grid uses finite normal values.
- bf16 -> output_dtype=uint16: stock's own output is not deterministic run to run; metadata only.
"""

import pytest
import torch
import ttnn

from ttnn.operations.g6_tilize_with_zero_padding import g6_tilize_with_zero_padding

DRAM = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG
HS, WS, BS = (
    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
    ttnn.TensorMemoryLayout.WIDTH_SHARDED,
    ttnn.TensorMemoryLayout.BLOCK_SHARDED,
)
INT_DTYPES = (ttnn.int32, ttnn.uint32, ttnn.uint16)


def _crs(x0, y0, x1, y1):
    return ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))})


def _sharded(layout, grid, shard_shape):
    return ttnn.MemoryConfig(
        layout, ttnn.BufferType.L1, ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    )


def _bits(t):
    t = t.contiguous()
    return t.view(torch.int16) if t.element_size() == 2 else t.view(torch.int32)


def _input(device, shape, dtype, memory_config=DRAM, seed=0):
    torch.manual_seed(seed)
    if dtype in INT_DTYPES:
        x = torch.randint(0, 30000, shape, dtype=torch.int32)
    else:
        x = torch.randn(shape) * 100
    return ttnn.from_torch(x, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=memory_config)


def _meta(t):
    return tuple(t.shape), tuple(t.padded_shape), t.dtype, t.layout, t.memory_config()


def _compare(expect_error, tt_in, *, values=True, **kwargs):
    try:
        stock = ttnn.tilize_with_zero_padding(tt_in, **kwargs)
    except Exception as e:  # stock refuses: the op must raise the same kind of error
        with expect_error(RuntimeError if isinstance(e, RuntimeError) else type(e), ""):
            g6_tilize_with_zero_padding(tt_in, **kwargs)
        return
    ours = g6_tilize_with_zero_padding(tt_in, **kwargs)
    bare_rank4 = not kwargs and len(tt_in.shape) == 4 and tt_in.layout == ttnn.ROW_MAJOR_LAYOUT
    if bare_rank4:  # documented deviation: logical = padded (g6 golden contract)
        assert tuple(ours.shape) == tuple(ours.padded_shape)
        assert _meta(ours)[1:] == _meta(stock)[1:]
    else:
        assert _meta(ours) == _meta(stock)
    if tt_in.layout == ttnn.TILE_LAYOUT:  # stock answers a tiled input as a view: same buffer, no program
        assert ours.buffer_address() == tt_in.buffer_address() == stock.buffer_address()
        return
    if values and stock.volume() > 0:
        s = stock.cpu().to_torch_with_padded_shape()
        o = ours.cpu().to_torch_with_padded_shape()
        assert torch.equal(_bits(o), _bits(s)), f"{int((_bits(o) != _bits(s)).sum())} elements differ"


# --- Part 1: the refusal file's call forms ------------------------------------------------------

REFUSAL_FORMS = [
    # 123 x  unexpected keyword argument 'use_multicore'
    ((1, 1, 1, 50304), ttnn.bfloat16, {"use_multicore": True}),
    ((1, 1, 1, 50304), ttnn.bfloat16, {"use_multicore": False}),
    # 9 x  rank 2 (float32)
    ((10, 10), ttnn.float32, {}),
    # 6 x  rank 1 (float32)
    ((30,), ttnn.float32, {}),
    # 3 x  unexpected keyword argument 'memory_config'
    ((1, 1, 30, 32), ttnn.bfloat16, {"memory_config": DRAM}),
]


@pytest.mark.parametrize("shape, dtype, kwargs", REFUSAL_FORMS, ids=str)
def test_refusal_forms(device, expect_error, shape, dtype, kwargs):
    _compare(expect_error, _input(device, shape, dtype), **kwargs)


# --- Part 2: grid of documented forms ------------------------------------------------------------

SHAPES = [
    (30,),
    (1,),
    (10, 10),
    (64, 64),
    (98, 1024),
    (5, 7, 9),
    (17, 32, 1094),
    (2, 3, 33, 40),
    (1, 1, 100, 7104),
    (3, 1, 315, 384),
    (2, 2, 3, 4, 5),
    (2, 34976),  # prime tile width (1093): the block width is capped by the L1 budget
]


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32, ttnn.int32, ttnn.uint32, ttnn.uint16], ids=str)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_dtype_rank_grid(device, expect_error, shape, dtype):
    _compare(expect_error, _input(device, shape, dtype), use_multicore=True)


OUT_DTYPES = [
    ttnn.bfloat16,
    ttnn.float32,
    ttnn.bfloat8_b,
    ttnn.bfloat4_b,
    ttnn.uint32,
    ttnn.int32,
    ttnn.uint16,
]


@pytest.mark.parametrize("out_dtype", OUT_DTYPES, ids=str)
@pytest.mark.parametrize("in_dtype", [ttnn.bfloat16, ttnn.float32, ttnn.int32, ttnn.uint32, ttnn.uint16], ids=str)
def test_output_dtype_grid(device, expect_error, in_dtype, out_dtype):
    nondeterministic_stock = (in_dtype, out_dtype) == (ttnn.bfloat16, ttnn.uint16)
    _compare(
        expect_error,
        _input(device, (2, 3, 33, 40), in_dtype),
        values=not nondeterministic_stock,
        output_dtype=out_dtype,
    )


MEMORY_CASES = [
    # (shape, input memory config, kwargs)
    ((1, 1, 40, 70), L1, {"use_multicore": True}),
    ((1, 1, 40, 70), L1, {"memory_config": DRAM}),
    ((1, 1, 40, 70), DRAM, {"memory_config": L1}),
    ((1, 1, 64, 64), _sharded(HS, _crs(0, 0, 1, 0), (32, 64)), {"use_multicore": True}),
    ((2, 3, 64, 96), _sharded(HS, _crs(0, 0, 3, 2), (32, 96)), {"memory_config": DRAM}),
    ((1, 1, 40, 64), _sharded(HS, _crs(0, 0, 1, 0), (32, 64)), {"memory_config": L1}),
    ((1, 1, 64, 128), _sharded(WS, _crs(0, 0, 3, 0), (64, 32)), {"use_multicore": True}),
    ((1, 1, 64, 128), _sharded(WS, _crs(0, 0, 1, 0), (64, 64)), {"memory_config": DRAM}),
    ((1, 1, 128, 256), _sharded(BS, _crs(0, 0, 3, 1), (64, 64)), {"use_multicore": True}),
    ((1, 1, 64, 64), _sharded(BS, _crs(0, 0, 1, 1), (32, 32)), {"memory_config": L1}),
    ((1, 1, 128, 256), DRAM, {"memory_config": _sharded(BS, _crs(0, 0, 3, 1), (64, 64))}),
    ((1, 1, 64, 128), DRAM, {"memory_config": _sharded(WS, _crs(0, 0, 3, 0), (64, 32))}),
    ((2, 3, 64, 96), DRAM, {"memory_config": _sharded(HS, _crs(0, 0, 3, 2), (32, 96))}),
    # stock refuses a TILE output with a non-tile shard: the op raises the same kind of error
    ((1, 1, 64, 40), _sharded(HS, _crs(0, 0, 1, 0), (32, 40)), {"use_multicore": True}),
]


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=str)
@pytest.mark.parametrize("shape, memory_config, kwargs", MEMORY_CASES, ids=str)
def test_memory_grid(device, expect_error, shape, memory_config, kwargs, dtype):
    _compare(expect_error, _input(device, shape, dtype, memory_config), **kwargs)


def test_sub_core_grids(device, expect_error):
    t = _input(device, (3, 1, 315, 384), ttnn.bfloat16)
    _compare(expect_error, t, sub_core_grids=_crs(1, 1, 2, 3))
    _compare(expect_error, t, use_multicore=False, sub_core_grids=_crs(0, 0, 1, 1))


def test_keyword_input_tensor(device, expect_error):
    t = _input(device, (10, 10), ttnn.bfloat16)
    out = g6_tilize_with_zero_padding(input_tensor=t)
    assert _meta(out) == _meta(ttnn.tilize_with_zero_padding(input_tensor=t))


def test_positional_extra_argument_refused(device, expect_error):
    t = _input(device, (10, 10), ttnn.bfloat16)
    with expect_error(TypeError, ""):
        g6_tilize_with_zero_padding(t, DRAM)


@pytest.mark.parametrize("kwargs", [{}, {"output_dtype": ttnn.float32}, {"memory_config": L1}], ids=str)
def test_tile_input_is_a_view(device, expect_error, kwargs):
    t = ttnn.from_torch(torch.randn(1, 1, 40, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    _compare(expect_error, t, **kwargs)


@pytest.mark.parametrize("shape", [(0,), (0, 32), (2, 0, 4), (0, 5, 7), (3, 0)], ids=str)
def test_zero_volume(device, expect_error, shape):
    t = ttnn.from_torch(torch.zeros(shape, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    _compare(expect_error, t, use_multicore=True)


def test_untilizable_dtype_refused(device, expect_error):
    t = ttnn.from_torch(
        torch.zeros(4, 40, dtype=torch.uint8), dtype=ttnn.uint8, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )
    _compare(expect_error, t)


def test_host_tensor_refused(expect_error):
    # Stock has no host path (it faults the process), so it is not called here; the op raises.
    t = ttnn.from_torch(torch.randn(1, 1, 33, 64, dtype=torch.bfloat16), layout=ttnn.ROW_MAJOR_LAYOUT)
    with expect_error(RuntimeError, ""):
        g6_tilize_with_zero_padding(t, use_multicore=True)

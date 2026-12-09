# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 6: gen_fill writes the same bits as ttnn.fill for every fill value.

Each case fills one input with the whole value list through gen_fill and through ttnn.fill and
compares the integer views. The list is dense around the float32 denormal range (both signs,
several magnitudes, the largest denormal, the min normal and doubles just below it that round up
to it), bfloat16 rounding edges and, for the int dtypes, truncation and range edges. A value
ttnn.fill refuses (uint16 outside [0, 65535]) must be refused by gen_fill with a RuntimeError too.

ttnn.fill is only the reference here; gen_fill never calls it.
"""

import struct

import pytest
import torch
import ttnn

from ttnn.operations.gen_fill import gen_fill


def _f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


FMIN = _f32(0x00800000)  # 1.17549435e-38, the float32 min normal
_DENORMALS = [
    1e-45,
    1e-40,
    1e-39,
    1e-38,
    _f32(0x00000001),
    _f32(0x00018000),
    _f32(0x007FFFFF),  # largest denormal
    FMIN * (1 - 2**-23),  # rounds to the largest denormal
    5e-324,  # rounds to 0 in float32
]
_NORMAL_EDGES = [
    FMIN,
    FMIN * (1 - 2**-25),  # a double just below FMIN that rounds up to it
    FMIN * (1 - 2**-30),
    FMIN * (1 + 1e-9),
    _f32(0x00800001),
    _f32(0x0080FFFF),  # bfloat16 truncation edges
    _f32(0x00808000),
    _f32(0x00810000),
    _f32(0x3F808000),
    _f32(0x3F80FFFF),
]
FLOAT_VALUES = [0.0, -0.0, 1.0, -1.5, 1 / 3, 3.4e38, float("inf"), float("-inf"), float("nan")]
FLOAT_VALUES += [s * v for v in _DENORMALS + _NORMAL_EDGES for s in (1, -1)]

INT_FLOAT_VALUES = [s * v for v in _DENORMALS[:4] for s in (1, -1)]
INT_FLOAT_VALUES += [0.5, -0.5, -0.99, -1.0, -1.5, 1.5, 32767.9, 32768.0, 65535.9, 65535.996, 65536.0, 70000.0]
INT_FLOAT_VALUES += [-32768.0, -70000.0, 2147483520.0, 2147483648.0, -2147483648.0, -2147483904.0]
INT_FLOAT_VALUES += [
    4294967040.0,
    4294967295.0,
    4294967296.0,
    1e10,
    -1e10,
    2.0**40 + 2.0**17,
    -(2.0**40 + 2.0**17),
]
INT_FLOAT_VALUES += [2.0**63, -(2.0**63), 1e19, 3.4e38, -3.4e38, float("inf"), float("-inf"), float("nan"), -0.0]
INT_INT_VALUES = [0, 1, -1, 65535, 65536, -32768, 2**31 - 1, -(2**31)]

_TORCH = {
    ttnn.float32: torch.float32,
    ttnn.bfloat16: torch.bfloat16,
    ttnn.int32: torch.int32,
    ttnn.uint32: torch.int64,
    ttnn.uint16: torch.int32,
}
SHAPE = (1, 1, 32, 64)


def _bits(tensor):
    t = ttnn.to_torch(tensor)
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16)
    return t.to(torch.int64) & 0xFFFFFFFF


def _outcome(fn):
    try:
        return _bits(fn())
    except RuntimeError as e:
        return e


def _compare(x, values, **kwargs):
    wrong = []
    for value in values:
        want = _outcome(lambda: ttnn.fill(x, value, **kwargs))
        got = _outcome(lambda: gen_fill(x, value, **kwargs))
        if isinstance(want, Exception) or isinstance(got, Exception):
            if not (isinstance(want, Exception) and isinstance(got, Exception)):
                wrong.append((value, "refused" if isinstance(want, Exception) else "filled", repr(got)[:80]))
        elif not torch.equal(got, want):
            wrong.append((value, hex(int(want.flatten()[0]) & 0xFFFFFFFF), hex(int(got.flatten()[0]) & 0xFFFFFFFF)))
    assert not wrong, f"{len(wrong)} values differ from ttnn.fill (value, ttnn.fill, gen_fill): {wrong}"


def _input(device, dtype, layout, memory_config=ttnn.DRAM_MEMORY_CONFIG, shape=SHAPE, tile=None):
    values = torch.randn(shape) + 7.0 if dtype in (ttnn.float32, ttnn.bfloat16) else torch.randint(1, 100, shape)
    return ttnn.from_torch(
        values.to(_TORCH[dtype]),
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=memory_config,
        tile=tile,
    )


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "rm"])
@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.bfloat16], ids=["float32", "bfloat16"])
def test_float_values_bit_equal(device, dtype, layout):
    _compare(_input(device, dtype, layout), FLOAT_VALUES)


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "rm"])
@pytest.mark.parametrize("dtype", [ttnn.int32, ttnn.uint32, ttnn.uint16], ids=["int32", "uint32", "uint16"])
def test_int_dtype_values_bit_equal(device, dtype, layout):
    _compare(_input(device, dtype, layout), INT_FLOAT_VALUES + INT_INT_VALUES)


@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.bfloat16], ids=["float32", "bfloat16"])
def test_float_values_bit_equal_l1_height_sharded(device, dtype):
    shape = (1, 1, 256, 64)
    memory_config = ttnn.create_sharded_memory_config(
        shape, ttnn.CoreGrid(y=1, x=8), ttnn.ShardStrategy.HEIGHT, use_height_and_width_as_shard_shape=False
    )
    _compare(_input(device, dtype, ttnn.TILE_LAYOUT, memory_config=memory_config, shape=shape), FLOAT_VALUES)


@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.bfloat16], ids=["float32", "bfloat16"])
def test_float_values_bit_equal_16x32_tile(device, dtype):
    _compare(_input(device, dtype, ttnn.TILE_LAYOUT, tile=ttnn.Tile((16, 32))), FLOAT_VALUES)

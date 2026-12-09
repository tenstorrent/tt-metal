# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 2: gen_fill answers every call ttnn's own unit tests make to ttnn.fill.

Each case replays one call form of ttnn_unit_test_refusals.md / ttnn's tests (shape, dtype,
layout, memory config, arguments) on gen_fill and on ttnn.fill with the same input, and compares
everything ttnn.fill returns: element bits, shape, padded shape, dtype, layout, memory config.
ttnn.fill is only the reference here; gen_fill never calls it.

Sources of the call forms:
- tests/ttnn/unit_tests/operations/eltwise/test_fill.py (int32 / uint32 / uint16, (1, 2))
- tests/ttnn/unit_tests/operations/eltwise/test_unary_ops_ttnn.py::test_fill (int32 / uint32, (64, 128))
- tests/ttnn/unit_tests/operations/eltwise/test_unary_category4_float32.py::test_fill and
  ::test_fill_signed_zero_program_cache (float32, (256, 256), (64, 64))
- tests/ttnn/unit_tests/operations/eltwise/test_unary_category4_bfloat16.py::test_fill_op
  (bfloat16, (1, 1, 256, 256))
- tests/ttnn/docs_examples/test_eltwise_unary_examples.py::test_fill (bfloat16, (2, 2))
plus the keyword forms ttnn.fill takes (memory_config=, output_tensor=) and ROW_MAJOR / L1 /
odd ranks, which no ttnn test exercises but the op now answers.
"""

import math

import pytest
import torch
import ttnn

from ttnn.operations.gen_fill import gen_fill

_TORCH = {
    ttnn.float32: torch.float32,
    ttnn.bfloat16: torch.bfloat16,
    ttnn.int32: torch.int32,
    ttnn.uint32: torch.int64,
    ttnn.uint16: torch.int32,
}

F32_MAX = torch.finfo(torch.float32).max
F32_TINY = torch.finfo(torch.float32).tiny
BF16_MAX = torch.finfo(torch.bfloat16).max
BF16_TINY = torch.finfo(torch.bfloat16).tiny

FLOAT32_VALUES = [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 100.0, -100.0, F32_TINY, -F32_TINY, F32_MAX, -F32_MAX]
FLOAT32_VALUES += [0.1, -10.0, 15.5, -29.5, 2147483647.0, -2147483648.0]
BF16_VALUES = [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 100.0, -100.0, BF16_TINY, -BF16_TINY, BF16_MAX, -BF16_MAX]
BF16_VALUES += [0.1, -3.4028235e38, -10.0, 15.5, -29.5, 2147483647.0, -2147483648.0]
UNARY_OPS_SCALARS = [1, -10, 15.5, -29.5, 0, 100, -100, 2147483647, -2147483648]


def _input(device, shape, dtype, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    torch.manual_seed(0)
    if dtype in (ttnn.float32, ttnn.bfloat16):
        values = torch.randn(shape, dtype=torch.float32) + 7.0
    else:
        values = torch.randint(1, 100, shape, dtype=_TORCH[dtype])
    return ttnn.from_torch(values, dtype=dtype, layout=layout, device=device, memory_config=memory_config)


def _bits(tensor):
    """Host bits of a device tensor: float types as same-width ints, ints widened to int64."""
    t = ttnn.to_torch(tensor)
    if t.dtype == torch.float32:
        return t.view(torch.int32)
    if t.dtype == torch.bfloat16:
        return t.view(torch.int16)
    return t.to(torch.int64)


def _assert_same(got, want, what):
    assert isinstance(got, ttnn.Tensor), f"{what}: returned {type(got).__name__}"
    for name, fn in (
        ("shape", lambda t: tuple(t.shape)),
        ("padded shape", lambda t: tuple(t.padded_shape)),
        ("dtype", lambda t: t.dtype),
        ("layout", lambda t: t.layout),
        ("memory config", lambda t: t.memory_config()),
        ("tensor topology", lambda t: str(t.tensor_topology())),
    ):
        assert fn(got) == fn(want), f"{what}: {name} {fn(got)} != ttnn.fill's {fn(want)}"
    g, w = _bits(got), _bits(want)
    wrong = (g != w).flatten().nonzero().flatten()
    assert not wrong.numel(), (
        f"{what}: {wrong.numel()} of {w.numel()} elements differ; first: got {int(g.flatten()[wrong[0]])}, "
        f"ttnn.fill {int(w.flatten()[wrong[0]])}"
    )


def _check(device, shape, dtype, value, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kwargs):
    x = _input(device, shape, dtype, layout, memory_config)
    before = _bits(x)
    want = ttnn.fill(x, value, **kwargs)
    got = gen_fill(x, value, **kwargs)
    _assert_same(got, want, f"{dtype} {shape} {layout} fill_value={value!r} {kwargs}")
    assert torch.equal(_bits(x), before), "input_tensor changed"
    return got


@pytest.mark.parametrize("value", [2147483647, -2147483648, 15.5])
def test_fill_py_int32(device, value):
    _check(device, (1, 2), ttnn.int32, value)


@pytest.mark.parametrize("value", [2147483647, 25.5, 4294967293, 1000000000, 4294967295])
def test_fill_py_uint32(device, value):
    _check(device, (1, 2), ttnn.uint32, value)


@pytest.mark.parametrize("value", [2, 43.5, 65535])
def test_fill_py_uint16(device, value):
    _check(device, (1, 2), ttnn.uint16, value)


@pytest.mark.parametrize("dtype", [ttnn.int32, ttnn.uint32], ids=["int32", "uint32"])
@pytest.mark.parametrize("scalar", UNARY_OPS_SCALARS)
def test_unary_ops_ttnn_fill(device, scalar, dtype):
    if dtype == ttnn.uint32:
        scalar = int(scalar)
    _check(device, (64, 128), dtype, scalar)


@pytest.mark.parametrize("value", FLOAT32_VALUES)
def test_category4_float32_fill(device, value):
    _check(device, (256, 256), ttnn.float32, value)


@pytest.mark.parametrize("value", BF16_VALUES)
def test_category4_bfloat16_fill(device, value):
    _check(device, (1, 1, 256, 256), ttnn.bfloat16, value)


def test_docs_example_fill(device):
    _check(device, (2, 2), ttnn.bfloat16, 3)


@pytest.mark.parametrize("fill_values", [(0.0, -0.0, 0.0), (-0.0, 0.0, -0.0)], ids=["pos_first", "neg_first"])
def test_fill_signed_zero_program_cache(device, fill_values):
    """test_unary_category4_float32::test_fill_signed_zero_program_cache on gen_fill: each sign of
    zero compiles its own program on first use and hits it on reuse."""
    x = _input(device, (64, 64), ttnn.float32)
    device.clear_program_cache()
    seen, prev = set(), device.num_program_cache_entries()
    for value in fill_values:
        out = gen_fill(x, value)
        entries = device.num_program_cache_entries()
        sign = math.copysign(1.0, value)
        if sign in seen:
            assert entries == prev, f"fill_value {value} should hit its cached program"
        else:
            assert entries > prev, f"fill_value {value} should compile a new program"
            seen.add(sign)
        prev = entries
        expected = torch.full((64, 64), value, dtype=torch.float32)
        assert torch.equal(ttnn.to_torch(out).view(torch.int32), expected.view(torch.int32))


# Keyword forms and placements ttnn.fill takes beyond those of its own tests.


@pytest.mark.parametrize("memory_config", [ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG], ids=["L1", "DRAM"])
def test_memory_config_kwarg(device, memory_config):
    _check(device, (3, 40, 70), ttnn.float32, 2.5, memory_config=memory_config)


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["TILE", "RM"])
@pytest.mark.parametrize(
    "shape, dtype",
    [
        ((3, 5, 7), ttnn.float32),
        ((2, 33, 65), ttnn.int32),
        ((4, 1, 40), ttnn.float32),
        ((2, 3, 32, 1000), ttnn.bfloat16),
        ((5, 64, 640), ttnn.float32),
        ((7, 9), ttnn.bfloat16),
    ],
    ids=str,
)
def test_shapes_layouts(device, shape, dtype, layout):
    _check(device, shape, dtype, -1.25 if dtype != ttnn.int32 else -7, layout=layout)


def test_l1_input(device):
    _check(device, (64, 96), ttnn.float32, 0.75, memory_config=ttnn.L1_MEMORY_CONFIG)


def test_output_tensor_kwarg(device):
    x = _input(device, (64, 128), ttnn.float32)
    out = _input(device, (64, 128), ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG)
    ref_out = _input(device, (64, 128), ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG)
    want = ttnn.fill(x, 4.0, output_tensor=ref_out)
    got = gen_fill(x, 4.0, output_tensor=out)
    assert got.buffer_address() == out.buffer_address()
    _assert_same(got, want, "output_tensor form")

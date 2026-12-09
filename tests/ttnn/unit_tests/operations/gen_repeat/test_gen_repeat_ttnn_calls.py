# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 1: gen_repeat answers every call ttnn's own unit tests make to ttnn.repeat.

Replays the call forms of ttnn_unit_test_refusals.md (and of the other ttnn tests that call
ttnn.repeat: data_movement/test_repeat.py, its docstring test, the program-cache test and the
MLA prefill test) and compares gen_repeat with ttnn.repeat run on the same input: values, shape,
padded shape, dtype, layout and memory config, and the buffer sharing (view / input itself)
where native launches no program.
"""

from functools import reduce
from math import prod

import pytest
import torch
import ttnn

from ttnn.operations.gen_repeat import gen_repeat

LAYOUTS = [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT]
DTYPES = [
    (torch.float32, ttnn.float32),
    (torch.bfloat16, ttnn.bfloat16),
    (torch.bfloat16, ttnn.bfloat8_b),
    (torch.int32, ttnn.int32),
    (torch.int32, ttnn.uint32),
    (torch.int16, ttnn.uint16),
]
SHAPES = [(1,), (2,), (2, 3), (4, 16, 3, 1), (4, 3, 1, 2, 2)]
REPEAT_SHAPES = [(1,), (1, 1), (1, 2), (4, 3, 2, 1), (2, 3, 4, 5, 2), (2048,)]


def _dtype_id(d):
    return str(d[1]).split(".")[-1]


def _same_values(want, got):
    """Bit-level equality of two readbacks (NaN payloads and signed zeros included)."""
    assert list(want.shape) == list(got.shape), f"shape {list(got.shape)} != {list(want.shape)}"
    assert want.dtype == got.dtype, f"readback dtype {got.dtype} != {want.dtype}"
    if want.is_floating_point():
        bits = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32}[want.dtype]
        want, got = want.contiguous().view(bits), got.contiguous().view(bits)
    differ = want != got
    assert not bool(
        differ.any()
    ), f"{int(differ.sum())} of {differ.numel()} values differ, first at {differ.nonzero()[0].tolist()}"


def _compare_with_native(input_tensor, reps, **kwargs):
    native = ttnn.repeat(input_tensor, reps, **kwargs)
    ours = gen_repeat(input_tensor, reps, **kwargs)
    assert list(ours.shape) == list(native.shape), f"shape {list(ours.shape)} != native {list(native.shape)}"
    assert list(ours.padded_shape) == list(native.padded_shape), "padded shape differs from native"
    assert ours.dtype == native.dtype
    assert ours.layout == native.layout
    assert ours.memory_config() == native.memory_config(), f"{ours.memory_config()} != {native.memory_config()}"
    if 0 in list(native.shape):
        return ours
    shares_native = native.buffer_address() == input_tensor.buffer_address()
    shares_ours = ours.buffer_address() == input_tensor.buffer_address()
    assert shares_ours == shares_native, f"native shares the input buffer: {shares_native}, gen_repeat: {shares_ours}"
    _same_values(ttnn.to_torch(native), ttnn.to_torch(ours))
    return ours


def _final_size(shape, reps):
    if len(shape) > len(reps):
        larger, smaller = shape, reps
    else:
        larger, smaller = reps, shape
    return prod(a * b for a, b in zip((1,) * (len(larger) - len(smaller)) + tuple(smaller), larger))


# --- data_movement/test_repeat.py::test_repeat / test_pc_repeat (the 175 refused calls) ---


@pytest.mark.parametrize("layout", LAYOUTS, ids=["rm", "tile"])
@pytest.mark.parametrize("dtype", DTYPES, ids=_dtype_id)
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
@pytest.mark.parametrize("repeat_shape", REPEAT_SHAPES, ids=lambda s: "r" + "_".join(map(str, s)))
def test_ttnn_test_repeat_calls(device, layout, dtype, shape, repeat_shape):
    torch_dtype, ttnn_dtype = dtype
    if layout == ttnn.TILE_LAYOUT and (
        prod(shape) % ttnn.TILE_SIZE != 0 or _final_size(shape, repeat_shape) % ttnn.TILE_SIZE != 0
    ):
        pytest.skip("ttnn's test skips it: not suitable for tile layout")
    if len(repeat_shape) < len(shape):
        pytest.skip("ttnn's test skips it: torch repeat dims shorter than the tensor's")
    if layout == ttnn.ROW_MAJOR_LAYOUT and ttnn_dtype == ttnn.bfloat8_b:
        pytest.skip("illegal config")
    if layout == ttnn.TILE_LAYOUT and ttnn_dtype == ttnn.uint16:
        pytest.skip("ttnn's test skips uint16 TILE")
    torch_input = torch.arange(0, reduce(lambda a, b: a * b, shape, 1), dtype=torch_dtype).reshape(shape)
    input_tensor = ttnn.from_torch(torch_input, layout=layout, device=device, dtype=ttnn_dtype)
    out = _compare_with_native(input_tensor, ttnn.Shape(repeat_shape))
    assert list(ttnn.to_torch(out).shape) == list(torch_input.repeat(repeat_shape).shape)


# --- the docstring test (every documented dtype / layout / interleaved buffer type) ---

DOC_DTYPE_LAYOUTS = [
    (dt, lay)
    for dt in (ttnn.bfloat16, ttnn.float32, ttnn.int32, ttnn.uint32, ttnn.uint16)
    for lay in (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT)
] + [(ttnn.bfloat8_b, ttnn.TILE_LAYOUT)]


def _doc_input(shape, dtype):
    torch.manual_seed(0)
    if dtype in (ttnn.int32,):
        return torch.randint(-(2**31), 2**31 - 1, shape, dtype=torch.int64).to(torch.int32)
    if dtype == ttnn.uint32:
        return torch.randint(0, 2**31 - 1, shape, dtype=torch.int64).to(torch.int32)
    if dtype == ttnn.uint16:
        return torch.randint(0, 2**15 - 1, shape, dtype=torch.int64).to(torch.int16)
    if dtype == ttnn.bfloat8_b:
        # One exponent: values that move into another shared-exponent block come back exactly.
        magnitude = 1 + torch.rand(shape)
        return torch.where(torch.rand(shape) < 0.5, -magnitude, magnitude)
    return torch.randn(shape, dtype=torch.float32).to(torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32)


@pytest.mark.parametrize("buffer_type", [ttnn.BufferType.DRAM, ttnn.BufferType.L1], ids=["dram", "l1"])
@pytest.mark.parametrize("dtype, layout", DOC_DTYPE_LAYOUTS, ids=lambda v: str(v).split(".")[-1])
def test_ttnn_docstring_calls(device, dtype, layout, buffer_type):
    memory_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, buffer_type)
    x = ttnn.from_torch(
        _doc_input((1, 1, 32, 32), dtype), dtype=dtype, layout=layout, device=device, memory_config=memory_config
    )
    _compare_with_native(x, [1, 2, 1, 2], memory_config=memory_config)
    _compare_with_native(x, [2])
    _compare_with_native(x, [2, 1, 1, 1, 3])
    _compare_with_native(x, [1, 0, 1, 1])
    _compare_with_native(x, [1, 2, 1, 1])
    # Not tile-aligned: values move across tiles (TILE) and across shared-exponent blocks (bfloat8_b).
    unaligned = ttnn.from_torch(
        _doc_input((1, 1, 30, 30), dtype), dtype=dtype, layout=layout, device=device, memory_config=memory_config
    )
    _compare_with_native(unaligned, [1, 2, 1, 2], memory_config=memory_config)


# --- views and placement: every rep 1, a memory_config change, an optional output ---


@pytest.mark.parametrize("layout", LAYOUTS, ids=["rm", "tile"])
def test_identity_and_placement(device, layout):
    torch.manual_seed(0)
    x = ttnn.from_torch(torch.randn(1, 1, 32, 32).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=layout, device=device)
    for reps in ([1, 1, 1, 1], [1, 1, 1, 1, 1], [1]):
        _compare_with_native(x, reps)
    _compare_with_native(x, [1, 1, 1, 1], memory_config=ttnn.L1_MEMORY_CONFIG)
    _compare_with_native(x, [1, 2, 1, 1], memory_config=ttnn.L1_MEMORY_CONFIG)
    preallocated = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 2, 32, 64]), ttnn.bfloat16, layout, device, ttnn.L1_MEMORY_CONFIG
    )
    out = gen_repeat(x, [1, 2, 1, 2], optional_output_tensor=preallocated)
    assert out.buffer_address() == preallocated.buffer_address()
    _same_values(ttnn.to_torch(ttnn.repeat(x, [1, 2, 1, 2])), ttnn.to_torch(out))


def test_repeat_dims_keyword(device):
    x = ttnn.from_torch(
        torch.arange(6).reshape(2, 3).to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
    )
    _same_values(ttnn.to_torch(ttnn.repeat(x, [2, 2])), ttnn.to_torch(gen_repeat(x, repeat_dims=[2, 2])))


# --- test_pc_with_different_shapes_in_sequence and test_mla_prefill_v_embedding_space ---


@pytest.mark.parametrize(
    "shape, reps, dtype",
    [
        ((1, 1, 256, 384), [64, 1, 1, 1], ttnn.bfloat16),
        ((1, 1, 256, 512), [1, 16, 1, 1], ttnn.bfloat16),
        ((1, 1, 1024, 512), [1, 16, 1, 1], ttnn.bfloat8_b),
    ],
    ids=["pc_256x384_r64", "mla_256x512_nh16", "mla_1024x512_nh16_bfp8"],
)
def test_ttnn_model_calls(device, shape, reps, dtype):
    torch.manual_seed(0)
    x = ttnn.from_torch(
        torch.randn(shape), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    _compare_with_native(x, ttnn.Shape(reps))


def test_program_cache_reuse(device):
    """test_pc_repeat: same config, new inputs -> one program, no new cache entry."""
    outs = []
    for i in range(3):
        t = torch.rand((4, 16, 3, 1), dtype=torch.bfloat16)
        x = ttnn.from_torch(t, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, dtype=ttnn.bfloat16)
        out = gen_repeat(x, ttnn.Shape((4, 3, 2, 1)))
        if i == 0:
            base = device.num_program_cache_entries()
        else:
            assert device.num_program_cache_entries() == base, "program cache entries differ on same configs"
        _same_values(t.repeat(4, 3, 2, 1), ttnn.to_torch(out))

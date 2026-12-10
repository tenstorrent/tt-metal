# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""L1-interleaved tensors borrowed in place (IN_PLACE_L1_INTERLEAVED, add_program_artifacts.py).

With a, b (or a number) and out interleaved in L1, the cluster of L1 bank k holds pages k, k + NB, ... of each tensor
back to back at the buffer's address, M = ceil(pages / NB) slots, so the call runs the sharded_in_place kernels with
every ring borrowed from its bank (interleaved_group()). Checked here: where it is taken (in_place_interleaved_pays()),
that every page is right with ragged banks (a bank with fewer pages adds its unused last slot too) and nothing beside
the result is written, every plan (a missing NEO leaves sentinel tiles), the result into a and into a tensor of the
caller's, a number, float32 and MX, and one device session with a tt-metal program before and an untilize after.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.add.add_test_utils import number_as_computed, pcc
from ttnn.operations.generated.add import add
from ttnn.operations.generated.add.add import _dispatch, default_compute_kernel_config
from ttnn.operations.generated.add.add_program_artifacts import (
    core_set_for,
    interleaved_group,
    select_regime,
    sharded_thread_plan,
)

SENTINEL = 12352.0  # exact in bfloat16 and float32
L1 = ttnn.L1_MEMORY_CONFIG


def _put(t, device, dtype=ttnn.bfloat16, memory_config=L1):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)


def _pair(device, shape, dtype=ttnn.bfloat16, seed=0, memory_config=L1):
    torch.manual_seed(seed)
    a, b = (_put(torch.randn(shape), device, dtype, memory_config) for _ in range(2))
    return a, b


def _check(got, a, b, dtype):
    """bfloat16 / MX: within one rounding of the float64 sum of the stored operands; float32: exact."""
    ta = ttnn.to_torch(a).double()
    tb = b if isinstance(b, float) else ttnn.to_torch(b).double()
    if isinstance(b, float) and dtype != ttnn.float32:
        tb = float(number_as_computed(b, dtype))  # the number's nearest bfloat16 value
    expected = ta + tb
    got = got.double()
    assert not (got == SENTINEL).any(), f"{int((got == SENTINEL).sum())} elements were never written"
    if dtype == ttnn.float32:
        assert torch.equal(got, expected.float().double()), (got - expected).abs().max()
    elif dtype == ttnn.bfloat16:
        assert torch.allclose(got, expected, rtol=2**-7, atol=1e-6), (got - expected).abs().max()
    else:
        assert pcc(got, expected) > 0.999


def _regime(device, a, b, out, activations=None):
    return select_regime(
        "number" if isinstance(b, float) else "none", (a, b, out), core_set_for(device), activations=activations
    )


@pytest.mark.parametrize(
    "shape,dtype,activations,expected",
    [
        ((1, 2, 33600), ttnn.bfloat16, None, "sharded_in_place"),  # M 33: C 1, FPU add
        ((1, 1, 2048, 256), ttnn.bfloat16, None, "sharded_in_place"),  # M 16
        ((1, 2, 400), ttnn.bfloat16, None, "sharded_in_place"),  # 13 banks of one page
        ((1, 2, 33600), ttnn.bfloat16, (("relu",), (), ()), "sharded_in_place"),  # the packer's clamp
        ((1, 1, 2048, 256), ttnn.float32, None, "sharded_in_place"),  # vector-unit add at C 4
        ((1, 1, 768, 256), ttnn.float32, None, "sharded_in_place"),  # ... at C 2
        ((1, 2, 33600), ttnn.float32, None, "valid_rows"),  # ... at C 1: not in place (H = 2: valid rows)
        ((1, 1, 2048, 256), ttnn.bfloat16, ((), ("silu",), ()), "sharded_in_place"),  # a list at C 4
        ((1, 2, 33600), ttnn.bfloat16, ((), ("silu",), ()), "valid_rows"),  # ... at C 1 (H = 2)
        ((1, 1, 768, 256), ttnn.bfloat16, (("gelu",), (), ()), "interleaved_stream"),  # ... at C 2
    ],
    ids=[
        "bf16-M33",
        "bf16-M16",
        "bf16-M1",
        "relu-M33",
        "f32-M16",
        "f32-M6",
        "f32-M33",
        "silu-M16",
        "silu-M33",
        "gelu-M6",
    ],
)
def test_where_taken(device, shape, dtype, activations, expected):
    a, b = _pair(device, shape, dtype)
    assert _regime(device, a, b, a, activations) == expected


def test_not_taken(device):
    """Not with a tensor outside L1 interleaved, outside the call's core set, or two tile grids; a number is."""
    shape = (1, 1, 64, 128)
    a, b = _pair(device, shape)
    d, _ = _pair(device, shape, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    assert interleaved_group(a, b, a, core_set_for(device)) is not None
    assert interleaved_group(a, 0.5, a, core_set_for(device)) is not None
    assert interleaved_group(a, d, a, core_set_for(device)) is None
    assert interleaved_group(a, b, d, core_set_for(device)) is None
    one = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    assert interleaved_group(a, b, a, one) is None
    row = _put(torch.randn(1, 1, 1, 128), device)
    assert interleaved_group(a, row, a, core_set_for(device)) is None


SHAPES = [(1, 2, 33600), (1, 1, 1600, 384), (1, 1, 1600, 128), (1, 2, 400), (1, 1, 17, 50), (32, 17), (4, 8, 32, 256)]


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32, ttnn.mxfp8_e4m3], ids=str)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_values_into_sentinel(device, shape, dtype):
    """In place (forced) into a sentinel result, with a sentinel tensor allocated after it: every page written, the
    neighbour untouched (a short bank's unused slot is the result's own)."""
    a, b = _pair(device, shape, dtype)
    out_dtype = ttnn.float32 if dtype == ttnn.float32 else ttnn.bfloat16  # an MX pair into bfloat16
    out = _put(torch.full(shape, SENTINEL), device, out_dtype)
    neighbour = _put(torch.full(shape, SENTINEL), device, out_dtype)
    assert interleaved_group(a, b, out, core_set_for(device)) is not None
    _dispatch(a, b, out, default_compute_kernel_config(), core_set_for(device), regime="sharded_in_place")
    _check(ttnn.to_torch(out), a, b, dtype)
    assert (ttnn.to_torch(neighbour).double() == SENTINEL).all()


@pytest.mark.parametrize("threads", [(1, 1, 1), (1, 2, 1), (2, 4, 2), (4, 4, 2)], ids=str)
def test_every_thread_ran(device, threads):
    """[1,1,2048,256]: 16 slots per bank, C of the plan (a NEO that did not run leaves its tiles at the sentinel)."""
    shape = (1, 1, 2048, 256)
    a, b = _pair(device, shape)
    out = _put(torch.full(shape, SENTINEL), device)
    assert sharded_thread_plan(16, threads)[1] == threads[1]
    _dispatch(
        a, b, out, default_compute_kernel_config(), core_set_for(device), regime="sharded_in_place", threads=threads
    )
    _check(ttnn.to_torch(out), a, b, ttnn.bfloat16)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=str)
def test_public_calls(device, dtype):
    """Through the public entry point: a fresh result, into a, into a tensor of the caller's, a number, RELU."""
    shape = (1, 1, 1600, 384)
    a, b = _pair(device, shape, dtype)
    _check(ttnn.to_torch(add(a, b)), a, b, dtype)
    _check(ttnn.to_torch(add(a, 0.5)), a, 0.5, dtype)
    given = _put(torch.full(shape, SENTINEL), device, dtype)
    assert add(a, b, output_tensor=given) is not None
    _check(ttnn.to_torch(given), a, b, dtype)
    relu = ttnn.to_torch(add(a, b, activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)])).double()
    expected = (ttnn.to_torch(a).double() + ttnn.to_torch(b).double()).clamp(min=0)
    assert torch.allclose(relu, expected, rtol=2**-7, atol=1e-6)
    ta, tb = ttnn.to_torch(a).double(), ttnn.to_torch(b).double()
    out = add(a, b, output_tensor=a)
    got = ttnn.to_torch(out).double()
    if dtype == ttnn.float32:
        assert torch.equal(got, (ta + tb).float().double())
    else:
        assert torch.allclose(got, ta + tb, rtol=2**-7, atol=1e-6)


def test_device_session(device):
    """In place after an implicit-sync tt-metal program (softmax) and before an untagged one (the untilize of
    to_layout), in one device session; then a DRAM add."""
    s, _ = _pair(device, (1, 1, 64, 128), seed=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.experimental.quasar.softmax(s, dim=-1)
    a, b = _pair(device, (1, 2, 33600))
    assert _regime(device, a, b, a) == "sharded_in_place"
    out = add(a, b)
    assert out.memory_config() == L1
    _check(ttnn.to_torch(ttnn.from_device(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT))), a, b, ttnn.bfloat16)
    c, d = _pair(device, (1, 1, 96, 96), seed=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    _check(ttnn.to_torch(add(c, d)), c, d, ttnn.bfloat16)

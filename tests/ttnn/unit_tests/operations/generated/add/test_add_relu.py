# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""A fused RELU, on the sum and on either operand.

1. The host's defines: (sum, a, b) -> ADD_ACTS_SUM / ADD_ACTS_A / ADD_ACTS_B, swapped with the operands.
2. The public call, every combination of the three RELUs, bfloat16 and float32, interleaved in DRAM and L1 and
   height-sharded (the in-place path): out = relu?(relu?(a) + relu?(b)).
3. Every broadcast with a RELU on each operand (the operands' roles swap under the hood: the RELU follows the
   operand), and a number b with a RELU on a or on the number.
4. Every thread ran, at every plan, into a sentinel-filled output, on the operand-RELU path (DEST, vector unit).
"""

import itertools

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.add.add_test_utils import (
    SENTINEL,
    TORCH_DTYPE,
    number_as_computed,
    put,
)
from ttnn.operations.generated.add import add
from ttnn.operations.generated.add.add import _dispatch, default_compute_kernel_config
from ttnn.operations.generated.add.add_program_artifacts import activation_defines, core_set_for, relu_number

PLANS = [(1, 1, 1), (1, 2, 1), (2, 2, 2), (1, 4, 1), (2, 4, 2)]
RELU_SETS = [r for r in itertools.product([False, True], repeat=3) if any(r)]


def _kwargs(relu):
    on_sum, on_a, on_b = relu
    return {
        "activations": [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)] if on_sum else None,
        "input_tensor_a_activations": [ttnn.UnaryOpType.RELU] if on_a else None,
        "input_tensor_b_activations": [ttnn.UnaryOpType.RELU] if on_b else None,
    }


def _expected(ta, tb, relu, dtype):
    on_sum, on_a, on_b = relu
    a, b = ta.double(), tb.double()
    if on_a:
        a = torch.relu(a)
    if on_b:
        b = torch.relu(b)
    total = a + b
    if on_sum:
        total = torch.relu(total)
    return total.to(TORCH_DTYPE[dtype]).double()


def _check(got, expected, dtype):
    got = got.double()
    assert got.shape == expected.shape, (got.shape, expected.shape)
    assert not (got == SENTINEL).any(), f"{int((got == SENTINEL).sum())} elements were never written"
    if dtype == ttnn.float32:
        assert torch.equal(got, expected), (got - expected).abs().max()
    else:
        assert torch.allclose(got, expected, rtol=2**-7, atol=1e-6), (got - expected).abs().max()


def test_relu_defines():
    assert activation_defines((False, False, False)) == {}
    assert activation_defines((True, False, False)) == {"ADD_ACTS_SUM": "1"}
    assert activation_defines((False, True, False)) == {"ADD_ACTS_A": "1"}
    assert activation_defines((False, True, False), swapped=True) == {"ADD_ACTS_B": "1"}
    assert activation_defines((True, True, True)) == {"ADD_ACTS_SUM": "1", "ADD_ACTS_A": "1", "ADD_ACTS_B": "1"}
    assert relu_number(-2.0) == 0.0 and relu_number(3.5) == 3.5


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "f32"])
@pytest.mark.parametrize("placement", ["DRAM", "L1", "height"])
@pytest.mark.parametrize("relu", RELU_SETS, ids=lambda r: "".join("SAB"[i] for i in range(3) if r[i]))
def test_public_call(device, relu, placement, dtype):
    torch.manual_seed(0)
    shape = (1, 1, 512, 256)  # 128 tiles: the L1 plan (2,4,2) and the in-place path engage
    ta, tb = torch.randn(shape).to(TORCH_DTYPE[dtype]), torch.randn(shape).to(TORCH_DTYPE[dtype])
    a, b = put(ta, device, dtype, placement), put(tb, device, dtype, placement)
    out = add(a, b, **_kwargs(relu))
    assert out.memory_config() == a.memory_config()
    _check(ttnn.to_torch(out), _expected(ta, tb, relu, dtype), dtype)


BROADCASTS = [
    ((1, 1, 96, 96), (1, 1, 1, 96)),  # over_h
    ((1, 1, 32, 64), (1, 1, 32, 1)),  # over_w
    ((1, 1, 64, 128), (1, 1, 1, 1)),  # over_hw, b one element
    ((4, 8, 32, 64), (32, 64)),  # over_leading
    ((1, 1, 32, 1), (1, 1, 32, 64)),  # a the smaller (swapped onto "b")
    ((1, 1, 32, 1), (1, 1, 1, 64)),  # each the smaller in one dimension (COL + ROW in DEST)
]


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "f32"])
@pytest.mark.parametrize(
    "relu", [(False, False, True), (False, True, False), (True, True, False)], ids=["B", "A", "SA"]
)
@pytest.mark.parametrize("pair", BROADCASTS, ids=lambda p: "+".join("x".join(map(str, s)) for s in p))
def test_broadcast(device, pair, relu, dtype):
    torch.manual_seed(1)
    ta, tb = torch.randn(pair[0]).to(TORCH_DTYPE[dtype]), torch.randn(pair[1]).to(TORCH_DTYPE[dtype])
    out = add(put(ta, device, dtype), put(tb, device, dtype), **_kwargs(relu))
    _check(ttnn.to_torch(out), _expected(ta, tb, relu, dtype), dtype)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "f32"])
@pytest.mark.parametrize("placement", ["DRAM", "height"])
@pytest.mark.parametrize(
    "relu", [(False, True, False), (False, False, True), (True, True, True)], ids=["A", "B", "SAB"]
)
def test_number(device, relu, placement, dtype):
    """A RELU on the first operand beside a number, and a RELU on the number itself."""
    torch.manual_seed(2)
    shape = (2, 1, 64, 128) if placement == "DRAM" else (1, 1, 2048, 256)
    ta = torch.randn(shape).to(TORCH_DTYPE[dtype])
    a = put(ta, device, dtype, placement)
    for number in (-0.75, 0.375):
        out = add(a, number, **_kwargs(relu))
        tb = number_as_computed(number, dtype).expand(shape)
        _check(ttnn.to_torch(out), _expected(ta, tb, relu, dtype), dtype)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "f32"])
@pytest.mark.parametrize("threads", PLANS, ids=lambda p: "R%dC%dW%d" % p)
def test_every_thread_ran(device, threads, dtype):
    torch.manual_seed(3)
    shape = (1, 1, 512, 256)  # 128 tiles: 4 per cluster, one per NEO at C = 4
    relu = (True, True, True)
    ta, tb = torch.randn(shape).to(TORCH_DTYPE[dtype]), torch.randn(shape).to(TORCH_DTYPE[dtype])
    a, b = put(ta, device, dtype, "L1"), put(tb, device, dtype, "L1")
    out = put(torch.full(shape, SENTINEL).to(TORCH_DTYPE[dtype]), device, dtype, "L1")
    _dispatch(a, b, out, default_compute_kernel_config(), core_set_for(device), threads=threads, activations=relu)
    _check(ttnn.to_torch(out), _expected(ta, tb, relu, dtype), dtype)


def test_one_device_session(device):
    """After softmax and before a tt-metal untilize, in one session, on the pack-RELU and the operand-RELU paths."""
    x = put(torch.randn(1, 1, 32, 64), device, ttnn.bfloat16)
    ttnn.experimental.quasar.softmax(x, dim=-1)
    for word in ("DRAM", "L1", "height"):
        for dtype in (ttnn.bfloat16, ttnn.float32):
            for relu in ((True, False, False), (False, True, True)):
                torch.manual_seed(4)
                shape = (1, 1, 2048, 256)
                ta, tb = torch.randn(shape).to(TORCH_DTYPE[dtype]), torch.randn(shape).to(TORCH_DTYPE[dtype])
                out = add(put(ta, device, dtype, word), put(tb, device, dtype, word), **_kwargs(relu))
                got = ttnn.to_torch(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT))
                _check(got, _expected(ta, tb, relu, dtype), dtype)

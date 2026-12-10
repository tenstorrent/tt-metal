# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Fused activations other than RELU, on the sum and on the first operand: any list of RELU, SILU, GELU, TANH, SIGMOID
and SQUARE, applied in order, as vector-unit chain elements after the add (sum) and on a's DEST slot before it.

1. The host's defines: a list -> its activation ids, swapped with the operands.
2. The public call, each activation alone and two in a row, on the sum and on a, bfloat16 and float32, interleaved in
   DRAM and L1 and height-sharded (the in-place path).
3. Every broadcast with a chain on a and on the sum (a's list follows a when the operands' roles swap).
4. A number b, with a chain on a and on the sum.
5. Every thread ran, at every plan, into a sentinel-filled output.

A result with a fused activation other than RELU is held to a PCC of 0.997 (bfloat16) / 0.9999 (float32), as
tt-metal's tests of its own Quasar add hold it.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.add.add_test_utils import (
    SENTINEL,
    TORCH_DTYPE,
    activated,
    activation_names,
    number_as_computed,
    pcc,
    put,
    unary_op_types,
)
from ttnn.operations.generated.add import add
from ttnn.operations.generated.add.add import _dispatch, default_compute_kernel_config
from ttnn.operations.generated.add.add_program_artifacts import activation_defines, core_set_for

PLANS = [(1, 1, 1), (1, 2, 1), (2, 2, 2), (1, 4, 1), (2, 4, 2)]
PCC = {ttnn.bfloat16: 0.997, ttnn.float32: 0.9999}
SINGLE = ["silu", "gelu", "tanh", "sigmoid", "square"]
CHAINS = [*SINGLE, "tanh+square", "relu+gelu", "sigmoid+relu"]


def _kwargs(on_sum, on_a):
    """The sum's list as UnaryWithParam (as ResNet passes it), a's as bare op types (as Llama and Qwen do)."""
    return {
        "activations": [ttnn.UnaryWithParam(k) for k in unary_op_types(on_sum)] or None,
        "input_tensor_a_activations": unary_op_types(on_a) or None,
    }


def _expected(ta, tb, on_sum, on_a):
    return activated(activated(ta.double(), on_a) + tb.double(), on_sum)


def _check(got, expected, dtype):
    got = got.double()
    assert got.shape == expected.shape, (got.shape, expected.shape)
    assert not (got == SENTINEL).any(), f"{int((got == SENTINEL).sum())} elements were never written"
    assert torch.isfinite(got).all()
    measured = pcc(got, expected)
    assert measured >= PCC[dtype], f"PCC {measured:.6f} < {PCC[dtype]}, max diff {(got - expected).abs().max():.4g}"


def test_activation_defines():
    assert activation_defines(((), (), ())) == {}
    assert activation_defines((("tanh", "square"), (), ())) == {"ADD_ACTS_SUM": "4,6"}
    assert activation_defines(((), ("silu",), ())) == {"ADD_ACTS_A": "2"}
    assert activation_defines(((), ("gelu",), ()), swapped=True) == {"ADD_ACTS_B": "3"}
    assert activation_defines((("sigmoid",), ("relu", "gelu"), True)) == {
        "ADD_ACTS_SUM": "5",
        "ADD_ACTS_A": "1,3",
        "ADD_ACTS_B": "1",
    }


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "f32"])
@pytest.mark.parametrize("placement", ["DRAM", "L1", "height"])
@pytest.mark.parametrize("on", ["sum", "a"])
@pytest.mark.parametrize("word", CHAINS)
def test_public_call(device, word, on, placement, dtype):
    torch.manual_seed(0)
    shape = (1, 1, 512, 256)  # 128 tiles: the L1 plan (2,4,2) and the in-place path engage
    ta, tb = torch.randn(shape).to(TORCH_DTYPE[dtype]), torch.randn(shape).to(TORCH_DTYPE[dtype])
    a, b = put(ta, device, dtype, placement), put(tb, device, dtype, placement)
    on_sum, on_a = (word, None) if on == "sum" else (None, word)
    out = add(a, b, **_kwargs(on_sum, on_a))
    assert out.memory_config() == a.memory_config()
    _check(ttnn.to_torch(out), _expected(ta, tb, on_sum, on_a), dtype)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "f32"])
@pytest.mark.parametrize(
    "acts", [("tanh+square", "silu"), ("relu", "gelu"), ("sigmoid", "relu")], ids=lambda p: "-".join(p)
)
def test_sum_and_a(device, acts, dtype):
    """Both lists at once, with the packer's RELU on the sum beside a chain on a, and a's RELU beside a sum chain."""
    torch.manual_seed(5)
    shape = (1, 1, 64, 128)
    ta, tb = torch.randn(shape).to(TORCH_DTYPE[dtype]), torch.randn(shape).to(TORCH_DTYPE[dtype])
    out = add(put(ta, device, dtype), put(tb, device, dtype), **_kwargs(*acts))
    _check(ttnn.to_torch(out), _expected(ta, tb, *acts), dtype)


BROADCASTS = [
    ((1, 1, 96, 96), (1, 1, 1, 96)),  # over_h
    ((1, 1, 32, 64), (1, 1, 32, 1)),  # over_w
    ((1, 1, 64, 128), (1, 1, 1, 1)),  # over_hw, b one element
    ((4, 8, 32, 64), (32, 64)),  # over_leading
    ((1, 1, 32, 1), (1, 1, 32, 64)),  # a the smaller (swapped onto "b")
    ((1, 1, 32, 1), (1, 1, 1, 64)),  # each the smaller in one dimension (COL + ROW in DEST)
]


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "f32"])
@pytest.mark.parametrize("acts", [("gelu", None), (None, "silu"), ("square", "tanh")], ids=["S", "A", "SA"])
@pytest.mark.parametrize("pair", BROADCASTS, ids=lambda p: "+".join("x".join(map(str, s)) for s in p))
def test_broadcast(device, pair, acts, dtype):
    torch.manual_seed(1)
    ta, tb = torch.randn(pair[0]).to(TORCH_DTYPE[dtype]), torch.randn(pair[1]).to(TORCH_DTYPE[dtype])
    out = add(put(ta, device, dtype), put(tb, device, dtype), **_kwargs(*acts))
    _check(ttnn.to_torch(out), _expected(ta, tb, *acts), dtype)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "f32"])
@pytest.mark.parametrize("placement", ["DRAM", "height"])
@pytest.mark.parametrize("acts", [(None, "gelu"), ("sigmoid", None), ("tanh", "relu+square")], ids=["A", "S", "SA"])
def test_number(device, acts, placement, dtype):
    """[1, 1, 128, 128] + a number with a GELU on a, and a chain on the sum."""
    torch.manual_seed(2)
    shape = (1, 1, 128, 128) if placement == "DRAM" else (1, 1, 2048, 256)
    ta = torch.randn(shape).to(TORCH_DTYPE[dtype])
    a = put(ta, device, dtype, placement)
    for number in (-0.75, 0.375):
        out = add(a, number, **_kwargs(*acts))
        tb = number_as_computed(number, dtype).expand(shape)
        _check(ttnn.to_torch(out), _expected(ta, tb, *acts), dtype)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "f32"])
@pytest.mark.parametrize("threads", PLANS, ids=lambda p: "R%dC%dW%d" % p)
def test_every_thread_ran(device, threads, dtype):
    torch.manual_seed(3)
    shape = (1, 1, 512, 256)  # 128 tiles: 4 per cluster, one per NEO at C = 4
    acts = ("tanh+square", "silu")
    ta, tb = torch.randn(shape).to(TORCH_DTYPE[dtype]), torch.randn(shape).to(TORCH_DTYPE[dtype])
    a, b = put(ta, device, dtype, "L1"), put(tb, device, dtype, "L1")
    out = put(torch.full(shape, SENTINEL).to(TORCH_DTYPE[dtype]), device, dtype, "L1")
    activations = (tuple(activation_names(acts[0])), tuple(activation_names(acts[1])), ())
    _dispatch(
        a, b, out, default_compute_kernel_config(), core_set_for(device), threads=threads, activations=activations
    )
    _check(ttnn.to_torch(out), _expected(ta, tb, *acts), dtype)


def test_one_device_session(device):
    """After softmax and before a tt-metal untilize, in one session, on the sum-chain and the operand-chain paths."""
    x = put(torch.randn(1, 1, 32, 64), device, ttnn.bfloat16)
    ttnn.experimental.quasar.softmax(x, dim=-1)
    for word in ("DRAM", "height"):
        for acts in (("gelu", None), (None, "silu")):
            torch.manual_seed(4)
            shape = (1, 1, 2048, 256)
            ta, tb = torch.randn(shape).to(torch.bfloat16), torch.randn(shape).to(torch.bfloat16)
            out = add(put(ta, device, ttnn.bfloat16, word), put(tb, device, ttnn.bfloat16, word), **_kwargs(*acts))
            got = ttnn.to_torch(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT))
            _check(got, _expected(ta, tb, *acts), ttnn.bfloat16)

# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Fused activations other than RELU on the second operand: any list of RELU, SILU, GELU, TANH, SIGMOID and SQUARE on
b, in order, before the sum: out = act(act_a(a) + act_b(b)).

1. The public call, each activation alone and two in a row on b, bfloat16 and float32, interleaved in DRAM and L1 and
   height-sharded (the in-place path), and beside lists on a and on the sum.
2. Every broadcast with a chain on b: b the resident operand (activated once per resident slice) and b the larger
   operand (the caller's b bound to tensor parameter "a").
3. A number b with a chain (applied once, to the number), beside a's and the sum's lists.
4. In one device session after softmax and before a tt-metal untilize.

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

PCC = {ttnn.bfloat16: 0.997, ttnn.float32: 0.9999}
CHAINS = ["silu", "gelu", "tanh", "sigmoid", "square", "tanh+square", "relu+gelu", "sigmoid+relu"]


def _kwargs(on_sum=None, on_a=None, on_b=None):
    """The sum's list as UnaryWithParam (as ResNet passes it), the operands' as bare op types."""
    return {
        "activations": [ttnn.UnaryWithParam(k) for k in unary_op_types(on_sum)] or None,
        "input_tensor_a_activations": unary_op_types(on_a) or None,
        "input_tensor_b_activations": unary_op_types(on_b) or None,
    }


def _expected(ta, tb, on_sum=None, on_a=None, on_b=None):
    return activated(activated(ta.double(), on_a) + activated(tb.double(), on_b), on_sum)


def _check(got, expected, dtype):
    got = got.double()
    assert got.shape == expected.shape, (got.shape, expected.shape)
    assert not (got == SENTINEL).any(), f"{int((got == SENTINEL).sum())} elements were never written"
    assert torch.isfinite(got).all()
    measured = pcc(got, expected)
    assert measured >= PCC[dtype], f"PCC {measured:.6f} < {PCC[dtype]}, max diff {(got - expected).abs().max():.4g}"


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "f32"])
@pytest.mark.parametrize("placement", ["DRAM", "L1", "height"])
@pytest.mark.parametrize("word", CHAINS)
def test_public_call(device, word, placement, dtype):
    torch.manual_seed(0)
    shape = (1, 1, 512, 256)  # 128 tiles: the L1 plan and the in-place path engage
    ta, tb = torch.randn(shape).to(TORCH_DTYPE[dtype]), torch.randn(shape).to(TORCH_DTYPE[dtype])
    a, b = put(ta, device, dtype, placement), put(tb, device, dtype, placement)
    out = add(a, b, **_kwargs(on_b=word))
    assert out.memory_config() == a.memory_config()
    _check(ttnn.to_torch(out), _expected(ta, tb, on_b=word), dtype)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "f32"])
@pytest.mark.parametrize(
    "acts", [(None, "silu", "tanh+square"), ("relu", None, "gelu"), ("sigmoid", "relu", "relu+silu")], ids=str
)
def test_with_other_lists(device, acts, dtype):
    torch.manual_seed(5)
    shape = (1, 1, 64, 128)
    ta, tb = torch.randn(shape).to(TORCH_DTYPE[dtype]), torch.randn(shape).to(TORCH_DTYPE[dtype])
    out = add(put(ta, device, dtype), put(tb, device, dtype), **_kwargs(*acts))
    _check(ttnn.to_torch(out), _expected(ta, tb, *acts), dtype)


BROADCASTS = [
    ((1, 1, 96, 96), (1, 1, 1, 96)),  # over_h: b a ROW slice
    ((1, 1, 32, 64), (1, 1, 32, 1)),  # over_w: b a COL tile per tile-row
    ((1, 1, 64, 128), (1, 1, 1, 1)),  # over_hw: b one element (SCALAR)
    ((4, 8, 32, 64), (32, 64)),  # over_leading: b held across images
    ((1, 1, 32, 1), (1, 1, 32, 64)),  # a the smaller: the caller's b bound to "a"
    ((1, 1, 32, 1), (1, 1, 1, 64)),  # COL a + ROW b in DEST
    ((1, 1, 1, 64), (1, 1, 32, 1)),  # ROW a + COL b: swapped
]


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "f32"])
@pytest.mark.parametrize(
    "acts", [(None, None, "gelu"), (None, "silu", "tanh"), ("square", None, "sigmoid+relu")], ids=["B", "AB", "SB"]
)
@pytest.mark.parametrize("pair", BROADCASTS, ids=lambda p: "+".join("x".join(map(str, s)) for s in p))
def test_broadcast(device, pair, acts, dtype):
    torch.manual_seed(1)
    ta, tb = torch.randn(pair[0]).to(TORCH_DTYPE[dtype]), torch.randn(pair[1]).to(TORCH_DTYPE[dtype])
    out = add(put(ta, device, dtype), put(tb, device, dtype), **_kwargs(*acts))
    _check(ttnn.to_torch(out), _expected(ta, tb, *acts), dtype)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "f32"])
@pytest.mark.parametrize("placement", ["DRAM", "height"])
@pytest.mark.parametrize(
    "acts", [(None, None, "tanh"), (None, "gelu", "silu"), ("sigmoid", None, "square+gelu")], ids=["B", "AB", "SB"]
)
def test_number(device, acts, placement, dtype):
    torch.manual_seed(2)
    shape = (1, 1, 128, 128) if placement == "DRAM" else (1, 1, 2048, 256)
    ta = torch.randn(shape).to(TORCH_DTYPE[dtype])
    a = put(ta, device, dtype, placement)
    for number in (-0.75, 0.375, 1):  # an int too; small enough that no list saturates the sum
        out = add(a, number, **_kwargs(*acts))
        tb = number_as_computed(number, dtype).expand(shape)
        _check(ttnn.to_torch(out), _expected(ta, tb, *acts), dtype)


def test_one_device_session(device):
    """After softmax and before a tt-metal untilize, on the stream, in-place and resident-slice paths."""
    x = put(torch.randn(1, 1, 32, 64), device, ttnn.bfloat16)
    ttnn.experimental.quasar.softmax(x, dim=-1)
    torch.manual_seed(4)
    for word, b_shape in (("DRAM", (1, 1, 512, 256)), ("height", (1, 1, 512, 256)), ("DRAM", (1, 1, 1, 256))):
        ta, tb = torch.randn(1, 1, 512, 256).to(torch.bfloat16), torch.randn(b_shape).to(torch.bfloat16)
        b_word = word if b_shape == (1, 1, 512, 256) else "DRAM"
        out = add(put(ta, device, ttnn.bfloat16, word), put(tb, device, ttnn.bfloat16, b_word), **_kwargs(on_b="gelu"))
        got = ttnn.to_torch(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT))
        _check(got, _expected(ta, tb, on_b="gelu"), ttnn.bfloat16)


# b resident (bound to "b"): a COL b over 20 tile-rows (pre-activated B_ACT_COL_ROWS rows at a time, a short last
# group), a ROW b over several chunks and images, a SCALAR b over many tiles, a FULL b held across images.
RESIDENT = [
    ((1, 1, 640, 96), (1, 1, 640, 1)),
    ((2, 3, 320, 256), (1, 1, 1, 256)),
    ((1, 1, 256, 512), (1, 1, 1, 1)),
    ((4, 2, 64, 128), (1, 2, 64, 128)),
]


def _artifacts(device, ta, tb, acts, **knobs):
    from ttnn.operations.generated.add.add import default_compute_kernel_config
    from ttnn.operations.generated.add.add_program_artifacts import core_set_for, create_program_artifacts

    a, b = put(ta, device, ttnn.bfloat16), put(tb, device, ttnn.bfloat16)
    out = put(torch.zeros(torch.broadcast_shapes(ta.shape, tb.shape)), device, ttnn.bfloat16)
    lists = tuple(tuple(activation_names(w)) for w in acts)
    spec, _, _ = create_program_artifacts(
        a, b, out, default_compute_kernel_config(), core_set=core_set_for(device), activations=lists, **knobs
    )
    return {d.unique_id for d in spec.dataflow_buffers}


@pytest.mark.parametrize("pair", RESIDENT, ids=lambda p: "+".join("x".join(map(str, s)) for s in p))
def test_once_per_slice_engages(device, pair):
    """The pre-pass ring exists exactly where b's list is on a resident b of the bfloat16 path, and only when on."""
    ta, tb = torch.randn(pair[0]), torch.randn(pair[1])
    assert "cb_b_act" in _artifacts(device, ta, tb, (None, None, "gelu"))
    assert "cb_b_act" not in _artifacts(device, ta, tb, (None, None, "gelu"), b_act_once=False)
    assert "cb_b_act" not in _artifacts(device, ta, tb, ("gelu", "silu", None))


@pytest.mark.parametrize("once", [True, False], ids=["once", "per_use"])
@pytest.mark.parametrize(
    "acts", [("relu", None, "gelu"), (None, "tanh", "silu+square"), (None, None, "sigmoid")], ids=["RB", "AB", "B"]
)
@pytest.mark.parametrize("pair", RESIDENT, ids=lambda p: "+".join("x".join(map(str, s)) for s in p))
def test_resident_b(device, pair, acts, once):
    from ttnn.operations.generated.add.add import _dispatch, default_compute_kernel_config
    from ttnn.operations.generated.add.add_program_artifacts import core_set_for

    torch.manual_seed(6)
    ta, tb = torch.randn(pair[0]).to(torch.bfloat16), torch.randn(pair[1]).to(torch.bfloat16)
    a, b = put(ta, device, ttnn.bfloat16), put(tb, device, ttnn.bfloat16)
    shape = torch.broadcast_shapes(ta.shape, tb.shape)
    out = put(torch.full(shape, SENTINEL), device, ttnn.bfloat16)
    lists = tuple(tuple(activation_names(w)) for w in acts)
    _dispatch(a, b, out, default_compute_kernel_config(), core_set_for(device), activations=lists, b_act_once=once)
    _check(ttnn.to_torch(out), _expected(ta, tb, *acts), ttnn.bfloat16)


@pytest.mark.parametrize("threads", [(1, 1, 1), (1, 2, 1), (1, 4, 1), (2, 4, 2)], ids=lambda p: "R%dC%dW%d" % p)
@pytest.mark.parametrize("pair", RESIDENT[:3], ids=lambda p: "+".join("x".join(map(str, s)) for s in p))
def test_every_thread_ran(device, pair, threads):
    from ttnn.operations.generated.add.add import _dispatch, default_compute_kernel_config
    from ttnn.operations.generated.add.add_program_artifacts import core_set_for

    torch.manual_seed(7)
    ta, tb = torch.randn(pair[0]).to(torch.bfloat16), torch.randn(pair[1]).to(torch.bfloat16)
    a, b = put(ta, device, ttnn.bfloat16, "L1"), put(tb, device, ttnn.bfloat16, "L1")
    shape = torch.broadcast_shapes(ta.shape, tb.shape)
    out = put(torch.full(shape, SENTINEL), device, ttnn.bfloat16, "L1")
    acts = (None, None, "tanh+square")
    lists = tuple(tuple(activation_names(w)) for w in acts)
    _dispatch(a, b, out, default_compute_kernel_config(), core_set_for(device), activations=lists, threads=threads)
    _check(ttnn.to_torch(out), _expected(ta, tb, *acts), ttnn.bfloat16)

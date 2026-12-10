# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""`output_tensor=` a tensor of the caller's.

The program writes into the caller's tile-layout tensor and the op returns that object. Its dtype and placement
are the result's whatever `memory_config` says, nothing is allocated for the result, and the operands keep their
values. A tensor whose shape differs from the broadcast shape by leading 1s only is accepted.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.add.add_test_utils import memory_config_for
from ttnn.operations.generated.add import add

_SMALL = (1, 1, 64, 128)


def _placed(device, word, shape):
    """The memory config of a word: "DRAM", "L1", or "L1/height", "L1/width", "L1/block" sized for `shape`."""
    return memory_config_for(device, shape, word.split("/")[-1])


def _tensor(device, values, dtype, word):
    return ttnn.from_torch(
        values, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=_placed(device, word, values.shape)
    )


def _check(device, out, target, ta, tb, a, b, expected, out_dtype):
    # The caller's object, holding the result, placed and typed as it was; operands unchanged.
    assert out is target
    assert target.dtype == out_dtype and target.layout == ttnn.TILE_LAYOUT
    got = ttnn.to_torch(target).float()
    if out_dtype == ttnn.float32:
        assert torch.equal(got, expected.float()), f"max diff {(got - expected.float()).abs().max()}"
    else:
        want = expected.to(torch.bfloat16).float()
        assert torch.allclose(got, want, rtol=2**-7, atol=1e-6), f"max diff {(got - want).abs().max()}"
    assert torch.equal(ttnn.to_torch(a).float(), ta.float())
    if b is not None:
        assert torch.equal(ttnn.to_torch(b).float(), tb.float())


@pytest.mark.parametrize("operands_in", ["DRAM", "L1", "L1/height"])
@pytest.mark.parametrize("into", ["DRAM", "L1", "L1/height", "L1/width", "L1/block"])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
def test_into_every_placement(device, operands_in, into, dtype):
    torch.manual_seed(14)
    tdtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    ta, tb = torch.randn(_SMALL, dtype=tdtype), torch.randn(_SMALL, dtype=tdtype)
    a, b = _tensor(device, ta, dtype, operands_in), _tensor(device, tb, dtype, operands_in)
    target = _tensor(device, torch.zeros(_SMALL), dtype, into)
    address, config = target.buffer_address(), target.memory_config()
    out = add(a, b, output_tensor=target)
    assert target.buffer_address() == address and target.memory_config() == config
    _check(device, out, target, ta, tb, a, b, ta.double() + tb.double(), dtype)


@pytest.mark.parametrize(
    "a_shape, b_shape",
    [
        ((2, 4, 128, 512), (2, 4, 1, 512)),  # over_h
        ((1, 1, 32, 64), (1, 1, 32, 1)),  # over_w
        (_SMALL, (1, 1, 1, 1)),  # over_hw
        ((4, 8, 32, 64), (32, 64)),  # over_leading
        ((1, 1, 32, 1), (1, 1, 32, 64)),  # a the smaller one
    ],
)
@pytest.mark.parametrize("into", ["DRAM", "L1/block"])
def test_broadcast_into_given(device, a_shape, b_shape, into):
    torch.manual_seed(14)
    ta, tb = torch.randn(a_shape, dtype=torch.bfloat16), torch.randn(b_shape, dtype=torch.bfloat16)
    a, b = _tensor(device, ta, ttnn.bfloat16, "DRAM"), _tensor(device, tb, ttnn.bfloat16, "DRAM")
    shape = torch.broadcast_shapes(a_shape, b_shape)
    target = _tensor(device, torch.zeros(shape), ttnn.bfloat16, into)
    out = add(a, b, output_tensor=target)
    _check(device, out, target, ta, tb, a, b, ta.double() + tb.double(), ttnn.bfloat16)


def test_number_and_relu_into_given(device):
    torch.manual_seed(14)
    ta = torch.randn(_SMALL, dtype=torch.bfloat16)
    a = _tensor(device, ta, ttnn.bfloat16, "DRAM")
    target = _tensor(device, torch.zeros(_SMALL), ttnn.bfloat16, "DRAM")
    out = add(a, 0.25, output_tensor=target, activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)])
    _check(device, out, target, ta, None, a, None, torch.relu(ta.double() + 0.25), ttnn.bfloat16)


def test_dtype_asked_for(device):
    """float32 operands into a bfloat16 tensor with `dtype=ttnn.bfloat16`."""
    torch.manual_seed(14)
    ta, tb = torch.randn(_SMALL), torch.randn(_SMALL)
    a, b = _tensor(device, ta, ttnn.float32, "DRAM"), _tensor(device, tb, ttnn.float32, "DRAM")
    target = _tensor(device, torch.zeros(_SMALL), ttnn.bfloat16, "DRAM")
    out = add(a, b, output_tensor=target, dtype=ttnn.bfloat16)
    _check(device, out, target, ta, tb, a, b, ta.double() + tb.double(), ttnn.bfloat16)


def test_output_tensor_decides_beside_memory_config(device):
    torch.manual_seed(14)
    ta, tb = torch.randn(_SMALL, dtype=torch.bfloat16), torch.randn(_SMALL, dtype=torch.bfloat16)
    a, b = _tensor(device, ta, ttnn.bfloat16, "L1/height"), _tensor(device, tb, ttnn.bfloat16, "L1/height")
    target = _tensor(device, torch.zeros(_SMALL), ttnn.bfloat16, "L1/block")
    out = add(a, b, output_tensor=target, memory_config=_placed(device, "L1/height", _SMALL))
    assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.BLOCK_SHARDED
    _check(device, out, target, ta, tb, a, b, ta.double() + tb.double(), ttnn.bfloat16)


@pytest.mark.parametrize("target_shape", [(1, 64, 128), (64, 128), (1, 1, 1, 64, 128)])
def test_leading_ones_differ(device, target_shape):
    """Leading dimensions of size 1 more or fewer do not matter; the tensor keeps its own shape."""
    torch.manual_seed(14)
    ta, tb = torch.randn(_SMALL, dtype=torch.bfloat16), torch.randn(_SMALL, dtype=torch.bfloat16)
    a, b = _tensor(device, ta, ttnn.bfloat16, "DRAM"), _tensor(device, tb, ttnn.bfloat16, "DRAM")
    target = _tensor(device, torch.zeros(target_shape), ttnn.bfloat16, "DRAM")
    out = add(a, b, output_tensor=target)
    assert out is target and tuple(target.shape) == target_shape
    got = ttnn.to_torch(target).float().reshape(_SMALL)
    want = (ta.double() + tb.double()).to(torch.bfloat16).float()
    assert torch.allclose(got, want, rtol=2**-7, atol=1e-6)


def test_refusals(device, expect_error):
    a = _tensor(device, torch.randn(_SMALL), ttnn.bfloat16, "DRAM")
    # not the broadcast shape (nor with leading 1s)
    with expect_error(ValueError, "add: output_tensor has shape"):
        add(a, a, output_tensor=_tensor(device, torch.zeros((5, *_SMALL)), ttnn.bfloat16, "DRAM"))
    # `dtype` and the tensor's dtype differ
    with expect_error(ValueError, "but output_tensor has"):
        add(a, a, dtype=ttnn.float32, output_tensor=_tensor(device, torch.zeros(_SMALL), ttnn.bfloat16, "DRAM"))
    # A float32 tensor beside bfloat16 operands is a float32 result, the sum exact in float32
    # (test_add_float32_result.py).
    out = _tensor(device, torch.zeros(_SMALL), ttnn.float32, "DRAM")
    assert add(a, a, output_tensor=out) is out
    want = (ttnn.to_torch(a).double() * 2).to(torch.float32)
    assert torch.equal(ttnn.to_torch(out), want)


def test_one_session_with_other_programs(device):
    """In one device session: after another program, and before one of tt-metal's own."""
    torch.manual_seed(14)
    ta, tb = torch.randn(_SMALL, dtype=torch.bfloat16), torch.randn(_SMALL, dtype=torch.bfloat16)
    a, b = _tensor(device, ta, ttnn.bfloat16, "DRAM"), _tensor(device, tb, ttnn.bfloat16, "DRAM")
    first = add(a, b)  # another program first
    target = _tensor(device, torch.zeros(_SMALL), ttnn.bfloat16, "L1/block")
    out = add(first, b, output_tensor=target)
    assert out is target
    rm = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)  # tt-metal's own program after
    want = ((ta.double() + tb.double()).to(torch.bfloat16).double() + tb.double()).to(torch.bfloat16).float()
    got = ttnn.to_torch(rm).float()
    assert torch.allclose(got, want, rtol=2**-6, atol=1e-6), f"max diff {(got - want).abs().max()}"

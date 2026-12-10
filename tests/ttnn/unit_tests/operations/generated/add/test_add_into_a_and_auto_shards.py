# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""`output_tensor=a`, and a sharded `memory_config` without a shard spec.

Into `a`: the result is in a's buffer and `a` comes back; `b` keeps its values. Every page of the result is written
after the same page of both operands was read (the ring order), so the sum is right also in place. A sharded `a`
keeps the in-place path, its shard backing both the a and the out ring.

A sharded config without a shard spec (ttnn.L1_{HEIGHT,WIDTH,BLOCK}_SHARDED_MEMORY_CONFIG): the result is sharded
like a sharded first operand (its layout, cores and shard shape scaled to the result), else like a sharded second
operand, else in the layout the config names with a shard spec the op makes, every shard whole tiles.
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


def _tensor(device, values, word, dtype=ttnn.bfloat16):
    return ttnn.from_torch(
        values, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=_placed(device, word, values.shape)
    )


def _close(got, expected, dtype=ttnn.bfloat16):
    got = got.float()
    if dtype == ttnn.float32:
        assert torch.equal(got, expected.float()), f"max diff {(got - expected.float()).abs().max()}"
        return
    want = expected.to(torch.bfloat16).float()
    assert torch.allclose(got, want, rtol=2**-7, atol=1e-6), f"max diff {(got - want).abs().max()}"


@pytest.mark.parametrize("placement", ["DRAM", "L1", "L1/height", "L1/width", "L1/block"])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32])
def test_into_a(device, placement, dtype):
    torch.manual_seed(22)
    tdtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    ta, tb = torch.randn(_SMALL, dtype=tdtype), torch.randn(_SMALL, dtype=tdtype)
    a, b = _tensor(device, ta, placement, dtype), _tensor(device, tb, placement, dtype)
    address, config = a.buffer_address(), a.memory_config()
    out = add(a, b, output_tensor=a)
    assert out is a and a.buffer_address() == address and a.memory_config() == config
    _close(ttnn.to_torch(a), ta.double() + tb.double(), dtype)
    assert torch.equal(ttnn.to_torch(b).float(), tb.float())


def test_residual_relu_into_a(device):
    """ResNet-50's layer-4 residual: two height-sharded [1,1,49,2048] operands, RELU, written into a."""
    torch.manual_seed(22)
    shape = (1, 1, 49, 2048)
    ta, tb = torch.randn(shape, dtype=torch.bfloat16), torch.randn(shape, dtype=torch.bfloat16)
    a, b = _tensor(device, ta, "L1/height"), _tensor(device, tb, "L1/height")
    out = add(a, b, output_tensor=a, activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)])
    assert out is a
    _close(ttnn.to_torch(a), torch.relu(ta.double() + tb.double()))
    assert torch.equal(ttnn.to_torch(b).float(), tb.float())


@pytest.mark.parametrize("b_shape", [(1, 1, 1, 128), (1, 1, 64, 1), ()])
def test_broadcast_into_a(device, b_shape):
    torch.manual_seed(22)
    ta = torch.randn(_SMALL, dtype=torch.bfloat16)
    a = _tensor(device, ta, "DRAM")
    if b_shape == ():
        b, tb = 1.5, torch.tensor(1.5)
    else:
        tb = torch.randn(b_shape, dtype=torch.bfloat16)
        b = _tensor(device, tb, "DRAM")
    out = add(a, b, output_tensor=a)
    assert out is a
    _close(ttnn.to_torch(a), ta.double() + tb.double())


_AUTO = {
    "height": lambda: ttnn.L1_HEIGHT_SHARDED_MEMORY_CONFIG,
    "width": lambda: ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
    "block": lambda: ttnn.L1_BLOCK_SHARDED_MEMORY_CONFIG,
}
_LAYOUT = {"height": "HEIGHT_SHARDED", "width": "WIDTH_SHARDED", "block": "BLOCK_SHARDED"}


@pytest.mark.parametrize("asked", ["height", "width", "block"])
@pytest.mark.parametrize("operands_in", ["DRAM", "L1"])
@pytest.mark.parametrize("shape", [_SMALL, (1, 1, 32, 2048), (3, 1, 50, 70)])
def test_auto_shards_the_op_sizes(device, asked, operands_in, shape):
    torch.manual_seed(22)
    ta, tb = torch.randn(shape, dtype=torch.bfloat16), torch.randn(shape, dtype=torch.bfloat16)
    a, b = _tensor(device, ta, operands_in), _tensor(device, tb, operands_in)
    out = add(a, b, memory_config=_AUTO[asked]())
    mc = out.memory_config()
    assert mc.buffer_type == ttnn.BufferType.L1
    assert mc.memory_layout == getattr(ttnn.TensorMemoryLayout, _LAYOUT[asked])
    assert all(d % 32 == 0 for d in mc.shard_spec.shape)
    _close(ttnn.to_torch(out), ta.double() + tb.double())


@pytest.mark.parametrize("asked", ["height", "block"])
@pytest.mark.parametrize(
    "a_in, b_in, like", [("L1/width", "DRAM", "a"), ("DRAM", "L1/height", "b"), ("L1/block", "L1/height", "a")]
)
def test_auto_follows_a_sharded_operand(device, asked, a_in, b_in, like):
    torch.manual_seed(22)
    ta, tb = torch.randn(_SMALL, dtype=torch.bfloat16), torch.randn(_SMALL, dtype=torch.bfloat16)
    a, b = _tensor(device, ta, a_in), _tensor(device, tb, b_in)
    out = add(a, b, memory_config=_AUTO[asked]())
    assert out.memory_config() == {"a": a, "b": b}[like].memory_config()
    _close(ttnn.to_torch(out), ta.double() + tb.double())


def test_auto_into_a_one_session_with_other_programs(device):
    """In one device session: after another program, then before a tt-metal program."""
    torch.manual_seed(22)
    ta, tb = torch.randn(_SMALL, dtype=torch.bfloat16), torch.randn(_SMALL, dtype=torch.bfloat16)
    a, b = _tensor(device, ta, "L1/height"), _tensor(device, tb, "L1/height")
    first = add(a, b, memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG)
    add(a, b, output_tensor=a)
    _close(ttnn.to_torch(ttnn.to_layout(a, ttnn.ROW_MAJOR_LAYOUT)), ta.double() + tb.double())
    _close(ttnn.to_torch(ttnn.to_layout(first, ttnn.ROW_MAJOR_LAYOUT)), ta.double() + tb.double())

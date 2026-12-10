# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""A number as the second operand (regime number_operand).

1. The host's word for the number: float32 bits beside float32, the nearest bfloat16 beside bfloat16.
2. The public call on small and on larger shapes, bfloat16 and float32, interleaved in DRAM and L1 and height- /
   width-sharded (the in-place path), the result placed like a.
3. The number's rounding itself: 1000.1 beside a bfloat16 tensor near -1000 is 1000 (the sums are multiples of 4).
4. Every thread ran, at every plan, into a sentinel-filled output (each NEO consumes its own number tile).
5. One device session: after softmax, before a tt-metal untilize (the explicit-sync tag handed back).
"""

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
from ttnn.operations.generated.add.add_program_artifacts import (
    core_set_for,
    number_tile_word,
    select_regime,
)

PLANS = [(1, 1, 1), (1, 2, 1), (2, 2, 2), (1, 4, 1), (2, 4, 2), (4, 4, 1)]


def _check(got, ta, number, dtype):
    expected = (ta.double() + number_as_computed(number, dtype).double()).to(TORCH_DTYPE[dtype]).double()
    got = got.double()
    assert got.shape == expected.shape, (got.shape, expected.shape)
    assert not (got == SENTINEL).any(), f"{int((got == SENTINEL).sum())} elements were never written"
    if dtype == ttnn.float32:
        assert torch.equal(got, expected), (got - expected).abs().max()
    else:
        assert torch.allclose(got, expected, rtol=2**-7, atol=1e-6), (got - expected).abs().max()


def test_number_word():
    assert number_tile_word(1.0, ttnn.bfloat16) == 0x3F80
    assert number_tile_word(1000.1, ttnn.bfloat16) == 0x447A  # 1000.0: the nearest bfloat16
    assert number_tile_word(1000.1, ttnn.float32) == 0x447A0666
    assert number_tile_word(-2, ttnn.float32) == 0xC0000000
    assert number_tile_word(1.00390625, ttnn.bfloat16) == 0x3F80  # 1 + 2^-8: a tie, to even


SHAPES = [(1, 1, 32, 64), (32, 17), (1, 2, 400), (2, 3, 64, 96), (1, 1, 2048, 256)]
NUMBERS = [0.37, -3, 1000.1]


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "f32"])
@pytest.mark.parametrize("placement", ["DRAM", "L1"])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_public_call(device, shape, placement, dtype):
    torch.manual_seed(0)
    ta = torch.randn(shape).to(TORCH_DTYPE[dtype])
    a = put(ta, device, dtype, placement)
    for number in NUMBERS:
        out = add(a, number)
        assert out.memory_config() == a.memory_config()
        _check(ttnn.to_torch(out), ta, number, dtype)


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "f32"])
@pytest.mark.parametrize("sharding", ["height", "width"])
@pytest.mark.parametrize(
    "shape", [(1, 1, 32, 64), (1, 1, 64, 128), (1, 1, 2048, 256)], ids=lambda s: "x".join(map(str, s))
)
def test_sharded_in_place(device, shape, sharding, dtype):
    torch.manual_seed(1)
    ta = torch.randn(shape).to(TORCH_DTYPE[dtype])
    a = put(ta, device, dtype, sharding)
    out = add(a, 2.5)
    assert out.memory_config() == a.memory_config()  # the result is allocated where a is
    _check(ttnn.to_torch(out), ta, 2.5, dtype)


def test_regime(device):
    a = put(torch.randn(1, 1, 64, 128), device, ttnn.bfloat16)
    core_set = core_set_for(device)
    assert select_regime("number", (a, 1.0, a), core_set) == "number_operand"
    s = put(torch.randn(1, 1, 2048, 256), device, ttnn.bfloat16, "height")
    assert select_regime("number", (s, 1.0, s), core_set) == "sharded_in_place"


def test_number_rounded_to_bfloat16(device):
    """Beside a bfloat16 tensor 1000.1 is 1000, so a near -1000 by multiples of 4 sums to multiples of 4."""
    torch.manual_seed(42)
    steps = torch.randint(-8, 9, (1, 1, 32, 64)).float()
    ta = (-(1000.0 + 4.0 * steps)).to(torch.bfloat16).float()  # as stored: above 1024 bfloat16 steps by 8
    got = ttnn.to_torch(add(put(ta, device, ttnn.bfloat16), 1000.1)).float()
    assert torch.equal(got, ta + 1000.0), (got - (ta + 1000.0)).abs().max()


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "f32"])
@pytest.mark.parametrize("placement", ["DRAM", "L1"])
@pytest.mark.parametrize("threads", PLANS, ids=lambda p: "R%dC%dW%d" % p)
def test_every_thread_ran(device, threads, placement, dtype):
    torch.manual_seed(2)
    shape = (1, 1, 512, 256)  # 128 tiles: 4 per cluster, one per NEO at C = 4
    ta = torch.randn(shape).to(TORCH_DTYPE[dtype])
    a = put(ta, device, dtype, placement)
    out = put(torch.full(shape, SENTINEL).to(TORCH_DTYPE[dtype]), device, dtype, placement)
    _dispatch(a, -1.75, out, default_compute_kernel_config(), core_set_for(device), threads=threads)
    _check(ttnn.to_torch(out), ta, -1.75, dtype)


def test_float32_special_values(device):
    """NaN and infinities beside a number are where IEEE arithmetic puts them, on the vector unit."""
    specials = torch.tensor([1.5, -2.0, 0.0, -0.0, float("inf"), float("-inf"), float("nan"), 3.0e38, -3.0e38])
    torch.manual_seed(3)
    ta = specials[torch.randint(0, len(specials), (1, 1, 64, 64))]
    a = put(ta, device, ttnn.float32)
    for number in (3.0e38, float("inf"), float("nan"), -0.5):
        got = ttnn.to_torch(add(a, number))
        expected = ta + torch.tensor(number, dtype=torch.float32)
        same = (got == expected) | (torch.isnan(got) & torch.isnan(expected))
        assert same.all(), f"{number}: {int((~same).sum())} elements differ"


def test_one_device_session(device):
    """After softmax and before a tt-metal untilize, in one session, on both paths."""
    x = put(torch.randn(1, 1, 32, 64), device, ttnn.bfloat16)
    ttnn.experimental.quasar.softmax(x, dim=-1)
    for word in ("DRAM", "L1", "height"):
        for dtype in (ttnn.bfloat16, ttnn.float32):
            torch.manual_seed(4)
            ta = torch.randn(1, 1, 2048, 256).to(TORCH_DTYPE[dtype])
            out = add(put(ta, device, dtype, word), 0.75)
            _check(ttnn.to_torch(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)), ta, 0.75, dtype)

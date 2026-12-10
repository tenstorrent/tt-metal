# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""A float32 result from bfloat16 (or MX) operands: `dtype=ttnn.float32`.

The result must equal the float64 sum of the stored operands rounded once to float32, bit for bit. The FPU add into
the 32-bit DEST is not (it drops low bits of the aligned smaller operand), so the compute kernel forms the sum in DEST
on the vector unit (ADD_WIDE_SUM, add_program_artifacts.wide_sum) on every regime, with a 32-bit DEST whatever the
caller's fp32_dest_acc_en (dest_config_for()).

1. Exact on every regime: interleaved DRAM and L1 (the L1 plan's DEST groups), sharded in place, the broadcasts of
   every role, a number, a caller's float32 tensor, the 16-bit DEST config, MX operands.
2. Fused activations beside a float32 result (RELU exact; a chain on a resident b graded by PCC).
3. One device session: a tt-metal program before, an untagged one (to_layout) after.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.add.add_test_utils import pcc, put
from ttnn.operations.generated.add import add
from ttnn.operations.generated.add.add_program_artifacts import dest_config_for, wide_sum


def _put(t, device, word="DRAM", dtype=ttnn.bfloat16):
    return put(t, device, dtype, word)


def _operands(device, a_shape, b_shape, word="DRAM", dtype=ttnn.bfloat16, seed=0):
    torch.manual_seed(seed)
    # exponents far apart in many pairs: the FPU add would drop b's low bits there
    ta, tb = torch.randn(a_shape) * 100, torch.randn(b_shape) * 0.01
    a, b = _put(ta, device, word, dtype), _put(tb, device, word, dtype)
    # the stored (decoded) values are what the reference adds
    return a, b, ttnn.to_torch(a).double(), ttnn.to_torch(b).double()


def _exact(out, expected64):
    got = ttnn.to_torch(out)
    expected = expected64.to(torch.float32)
    assert out.dtype == ttnn.float32 and got.dtype == torch.float32
    assert tuple(got.shape) == tuple(expected.shape)
    diff = got != expected
    assert not diff.any(), f"{int(diff.sum())} of {diff.numel()} elements differ (max {(got - expected).abs().max()})"


CASES = {
    "dram": ((1, 1, 64, 128), None, "DRAM"),
    "l1-plan": ((1, 2, 33600), None, "L1"),  # 1050 tiles in L1: the L1 plan, DEST groups of 4
    "ragged": ((1, 1, 17, 50), None, "DRAM"),
    "height-in-place": ((1, 1, 2048, 256), None, "height"),
    "width-in-place": ((1, 1, 2048, 256), None, "width"),
    "over-h": ((2, 1, 128, 256), (2, 1, 1, 256), "DRAM"),
    "over-h-swapped": ((1, 512), (128, 512), "DRAM"),
    "over-w": ((1, 1, 64, 128), (1, 1, 64, 1), "DRAM"),
    "over-hw": ((1, 1, 64, 128), (1, 1, 1, 1), "DRAM"),
    "col-beside-row": ((1, 1, 64, 1), (1, 1, 1, 128), "DRAM"),
    "over-leading": ((2, 3, 64, 128), (1, 3, 64, 128), "L1"),
}


@pytest.mark.parametrize("case", list(CASES))
def test_exact_every_regime(device, case):
    a_shape, b_shape, word = CASES[case]
    a, b, ta, tb = _operands(device, a_shape, b_shape or a_shape, word)
    _exact(add(a, b, dtype=ttnn.float32), ta + tb)


def test_exact_with_a_16_bit_dest_config(device):
    """The caller's fp32_dest_acc_en=False: the DEST is 32-bit all the same (a 16-bit one rounds the sum)."""
    a, b, ta, tb = _operands(device, (1, 1, 64, 128), (1, 1, 64, 128))
    config = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False)
    assert dest_config_for(
        a,
        config,
        ttnn.allocate_tensor_on_device(
            ttnn.TensorSpec(ttnn.Shape([1, 1, 64, 128]), ttnn.float32, ttnn.TILE_LAYOUT), device
        ),
    ).fp32_dest_acc_en
    _exact(add(a, b, dtype=ttnn.float32, compute_kernel_config=config), ta + tb)


def test_exact_beside_a_number(device):
    """The number is its nearest bfloat16 beside bfloat16 operands (1000.1 -> 1000), then the sum exact."""
    torch.manual_seed(1)
    ta = torch.randn(1, 1, 32, 64) - 1000
    a = _put(ta, device)
    _exact(add(a, 1000.1, dtype=ttnn.float32), ttnn.to_torch(a).double() + 1000.0)


def test_exact_into_a_float32_tensor_of_the_callers(device):
    """An output_tensor of float32 beside bfloat16 operands is a float32 result (no `dtype`)."""
    a, b, ta, tb = _operands(device, (1, 1, 64, 128), (1, 1, 64, 128), "L1")
    out = _put(torch.zeros(1, 1, 64, 128), device, "DRAM", ttnn.float32)
    got = add(a, b, output_tensor=out)
    assert got is out
    _exact(out, ta + tb)


@pytest.mark.parametrize("dtype", [ttnn.mxfp8_e4m3, ttnn.mxint8])
def test_exact_from_mx_operands(device, dtype):
    a, b, ta, tb = _operands(device, (1, 1, 64, 128), (1, 1, 64, 128), "DRAM", dtype)
    _exact(add(a, b, dtype=ttnn.float32), ta + tb)


def test_relu_beside_a_float32_result(device):
    a, b, ta, tb = _operands(device, (1, 1, 64, 128), (1, 1, 64, 128))
    relu = [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)]
    _exact(
        add(a, b, dtype=ttnn.float32, activations=relu, input_tensor_a_activations=relu),
        torch.relu(torch.relu(ta) + tb),
    )


def test_chain_on_a_resident_b(device):
    """b's list per use in DEST (no bfloat16 cb_b_act beside a float32 result)."""
    a, b, ta, tb = _operands(device, (2, 1, 128, 256), (2, 1, 1, 256))
    got = ttnn.to_torch(add(a, b, dtype=ttnn.float32, input_tensor_b_activations=[ttnn.UnaryOpType.TANH])).double()
    expected = ta + torch.tanh(tb)
    assert pcc(got, expected) >= 0.9999


def test_wide_sum_selection():
    assert wide_sum(ttnn.bfloat16, ttnn.float32)
    assert wide_sum(ttnn.mxint8, ttnn.float32)
    assert not wide_sum(ttnn.float32, ttnn.float32)  # float32 operands are added on the vector unit anyway
    assert not wide_sum(ttnn.bfloat16, ttnn.bfloat16)


def test_one_device_session(device):
    """A tt-metal program before the op, an untagged one (to_layout) after it, in one session."""
    a, b, ta, tb = _operands(device, (1, 1, 64, 128), (1, 1, 64, 128))
    ttnn.to_layout(a, ttnn.ROW_MAJOR_LAYOUT)
    out = add(a, b, dtype=ttnn.float32)
    rm = ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)
    assert torch.equal(ttnn.to_torch(rm), (ta + tb).to(torch.float32))
    _exact(out, ta + tb)

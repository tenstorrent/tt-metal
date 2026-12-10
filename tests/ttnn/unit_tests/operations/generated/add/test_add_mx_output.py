# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The eight MX types as the result's dtype.

The output ring carries the result's dtype (its entry size is the output's page size, its format metadata the
output's dtype), so the packer encodes the sum into the MX format and the writer moves the encoded page. Pinned here
on the stream and on every other regime: a broadcast, a number, a fused RELU, a sharded shard group, a caller's MX
tensor. An MX result is held to this: it equals the reference rounded to the MX format (from bfloat16 operands either
rounding: the sum rounded once, or rounded to bfloat16 first) in at least 99% of the elements.

An MX `dtype` whose result would be row-major is refused: an MX tensor has no row-major form.

thread_plan_for() reads the result's format. With the operands in L1, a DRAM result narrower than an operand page
leaves the NEOs as the bound, so the L1 plan is taken; with DRAM operands or a result as wide as an operand, (1, 1, 1).
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.add.add_test_utils import as_stored, sharded_memory_config
from ttnn.operations._op_contract import SupportRefusal
from ttnn.operations.generated.add import add
from ttnn.operations.generated.add.axes import MX
from ttnn.operations.generated.add.add_program_artifacts import L1_THREAD_PLAN, THREAD_PLAN, thread_plan_for


def _put(t, device, dtype, config=ttnn.DRAM_MEMORY_CONFIG, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t, dtype=dtype, layout=layout, device=device, memory_config=config)


def _grade(out, reference, mx, in_dtype):
    assert out.dtype == mx and out.layout == ttnn.TILE_LAYOUT
    got = ttnn.to_torch(out).double()
    once = as_stored(reference.float(), mx).double()
    match = got == once
    if in_dtype == ttnn.bfloat16:
        twice = as_stored(reference.to(torch.bfloat16).float(), mx).double()
        match = match | (got == twice)
    exact = match.double().mean().item()
    assert exact >= 0.99, f"{mx}: {exact:.4f} of the elements equal the reference rounded to it"


@pytest.mark.parametrize("in_dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("mx", MX, ids=[d.name.lower() for d in MX])
def test_mx_result_stream(device, mx, in_dtype):
    torch.manual_seed(3)
    shape = (1, 2, 400)  # non-aligned W: the padding of the last tile is encoded with the block
    a, b = _put(torch.randn(shape), device, in_dtype), _put(torch.randn(shape), device, in_dtype)
    reference = ttnn.to_torch(a).double() + ttnn.to_torch(b).double()
    _grade(add(a, b, dtype=mx), reference, mx, in_dtype)


@pytest.mark.parametrize("case", ["over_h", "over_w", "number", "relu", "height_sharded", "given_tensor"])
@pytest.mark.parametrize("mx", [ttnn.mxfp8_e4m3, ttnn.mxfp4, ttnn.mxint8], ids=["mxfp8_e4m3", "mxfp4", "mxint8"])
def test_mx_result_paths(device, mx, case):
    torch.manual_seed(5)
    in_dtype = ttnn.bfloat16
    shape = (1, 1, 64, 256)
    ta = torch.randn(shape)
    kwargs = {"dtype": mx}
    if case == "over_h":
        b_t = torch.randn((1, 1, 1, 256))
    elif case == "over_w":
        b_t = torch.randn((1, 1, 64, 1))
    else:
        b_t = torch.randn(shape)
    config = ttnn.DRAM_MEMORY_CONFIG
    if case == "height_sharded":
        config = sharded_memory_config("height", shape, ttnn.TILE_LAYOUT, device)
    a = _put(ta, device, in_dtype, config)
    if case == "number":
        b = 0.75
        b_ref = torch.tensor(0.75, dtype=torch.float64)
    else:
        b = _put(b_t, device, in_dtype, config)
        b_ref = ttnn.to_torch(b).double()
    a_ref = ttnn.to_torch(a).double()
    reference = a_ref + b_ref
    if case == "relu":
        kwargs["activations"] = [ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)]
        reference = torch.relu(reference)
    given = None
    if case == "given_tensor":
        given = _put(torch.zeros(shape), device, mx)
        kwargs = {"output_tensor": given}
    out = add(a, b, **kwargs)
    if case == "height_sharded":
        assert out.memory_config().memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED
    if given is not None:
        assert out is given
    _grade(out, reference, mx, in_dtype)


@pytest.mark.parametrize("mx", [ttnn.mxint8, ttnn.mxfp4], ids=["mxint8", "mxfp4"])
@pytest.mark.parametrize("b_is_number", [False, True], ids=["tensor", "number"])
def test_mx_row_major_result_refused(device, expect_error, mx, b_is_number):
    """Both operands row-major (or the first beside a number), no output_tensor, an MX dtype."""
    shape = (1, 1, 32, 64)
    a = _put(torch.randn(shape), device, ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    b = 1.5 if b_is_number else _put(torch.randn(shape), device, ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    with expect_error(SupportRefusal, "with a row-major result is refused"):
        add(a, b, dtype=mx)


@pytest.mark.parametrize(
    "operands, result, plan",
    [
        ("l1", ttnn.mxfp4, L1_THREAD_PLAN),
        ("l1", ttnn.mxfp8_e4m3, L1_THREAD_PLAN),
        ("l1", ttnn.bfloat16, THREAD_PLAN),  # as wide as an operand page: the DRAM write binds
        ("dram", ttnn.mxfp4, THREAD_PLAN),  # the DRAM reads bind
    ],
    ids=["l1_mxfp4", "l1_mxfp8", "l1_bf16", "dram_mxfp4"],
)
def test_plan_for_result_format(device, operands, result, plan):
    torch.manual_seed(7)
    shape = (1, 2, 12288)  # 384 tiles: 12 per cluster, the L1 plan's threshold
    config = ttnn.L1_MEMORY_CONFIG if operands == "l1" else ttnn.DRAM_MEMORY_CONFIG
    a, b = _put(torch.randn(shape), device, ttnn.bfloat16, config), _put(
        torch.randn(shape), device, ttnn.bfloat16, config
    )
    probe = _put(torch.zeros(shape), device, result)  # a DRAM result of that format
    assert thread_plan_for((a, b, probe), 12) == plan
    out = add(a, b, dtype=result, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    reference = ttnn.to_torch(a).double() + ttnn.to_torch(b).double()
    if result in MX:
        _grade(out, reference, result, ttnn.bfloat16)
    else:
        assert torch.allclose(ttnn.to_torch(out).double(), reference, rtol=2**-7, atol=2**-7)

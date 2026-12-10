# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The eight MX types as operands.

The operand rings carry the MX pages and the unpacker decodes them to bfloat16; the add, and any srcB broadcast, is the
bfloat16 one, on every regime. Two things are particular to MX operands and pinned here:

- the rings the program writes itself are bfloat16 beside MX operands (kernel_tile_format()): the number tile of
  regime number_operand (the number is a bfloat16 value, which an MX-formatted ring would decode as a block), and
  cb_b_act, b's activated resident slice (an MX intermediate would round it once more);
- MX operands keep a 32-bit DEST whatever the caller's fp32_dest_acc_en (dest_config_for()): the sum of two decoded MX
  values (a one-element block keeps all its bits) or of one and a bfloat16 number can have more bits than a 16-bit
  DEST holds, which would round it twice.

The result of MX operands is held to this: it equals the reference rounded once to the MX format in at least 99% of
the elements. MX beside a number in a shape that is not tile-aligned: test_add_mx_number_edge.py.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.add.add_test_utils import (
    activated,
    as_stored,
    number_as_computed,
    pcc,
    sharded_memory_config,
)
from ttnn.operations.generated.add import add
from ttnn.operations.generated.add.axes import MX
from ttnn.operations.generated.add.add_program_artifacts import dest_config_for, kernel_tile_format

U = ttnn.UnaryOpType


def _config(fp32):
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=fp32, math_approx_mode=False
    )


def _put(t, device, dtype, config=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=config)


def _exact(out, reference, mx):
    assert out.dtype == mx and out.layout == ttnn.TILE_LAYOUT
    got = ttnn.to_torch(out).double()
    once = as_stored(reference.float(), mx).double()
    return (got == once).double().mean().item()


CASES = {
    "none": ((1, 1, 64, 128), (1, 1, 64, 128)),
    "over_h": ((1, 1, 64, 128), (1, 1, 1, 128)),
    "over_w": ((1, 1, 32, 64), (1, 1, 32, 1)),
    "over_hw": ((1, 1, 64, 128), (1, 1, 1, 1)),
    "col_beside_row": ((1, 1, 32, 1), (1, 1, 1, 64)),
    "number": ((1, 1, 32, 64), None),
}


@pytest.mark.parametrize("fp32", [True, False], ids=["dest32", "dest16"])
@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("mx", MX, ids=[d.name.lower() for d in MX])
def test_mx_operands(device, mx, case, fp32):
    torch.manual_seed(26)
    a_shape, b_shape = CASES[case]
    a = _put(torch.randn(a_shape), device, mx)
    if b_shape is None:
        b = float(torch.randn(()))
        b_ref = number_as_computed(b, mx)
    else:
        b = _put(torch.randn(b_shape), device, mx)
        b_ref = ttnn.to_torch(b).double()
    reference = ttnn.to_torch(a).double() + b_ref
    exact = _exact(add(a, b, compute_kernel_config=_config(fp32)), reference, mx)
    assert exact >= 0.99, f"{mx} {case}: {exact:.4f} of the elements equal the sum rounded to it"


@pytest.mark.parametrize("case", ["number_b_relu", "row_b_tanh", "a_relu", "height_number"])
@pytest.mark.parametrize("mx", [ttnn.mxfp8_e4m3, ttnn.mxint8, ttnn.mxint2], ids=["mxfp8_e4m3", "mxint8", "mxint2"])
def test_mx_operand_paths(device, mx, case):
    """The number tile and cb_b_act in bfloat16; the in-place path with a number."""
    torch.manual_seed(7)
    shape = (1, 1, 64, 128)
    config = ttnn.DRAM_MEMORY_CONFIG
    if case == "height_number":
        config = sharded_memory_config("height", shape, ttnn.TILE_LAYOUT, device)
    a = _put(torch.randn(shape), device, mx, config)
    kwargs, a_names, b_names = {}, (), ()
    if case in ("number_b_relu", "height_number"):
        b = -0.75 if case == "number_b_relu" else 0.6
        b_ref = number_as_computed(b, mx)
    else:
        b = _put(torch.randn((1, 1, 1, 128) if case == "row_b_tanh" else shape), device, mx)
        b_ref = ttnn.to_torch(b).double()
    if case == "number_b_relu":
        b_names = ("relu",)
        kwargs["input_tensor_b_activations"] = [ttnn.UnaryWithParam(U.RELU)]
    elif case == "row_b_tanh":
        b_names = ("tanh",)
        kwargs["input_tensor_b_activations"] = [ttnn.UnaryWithParam(U.TANH)]
    elif case == "a_relu":
        a_names = ("relu",)
        kwargs["input_tensor_a_activations"] = [ttnn.UnaryWithParam(U.RELU)]
    reference = activated(ttnn.to_torch(a).double(), a_names) + activated(b_ref, b_names)
    out = add(a, b, **kwargs)
    got = ttnn.to_torch(out).double()
    once = as_stored(reference.float(), mx).double()
    if case == "row_b_tanh":  # a chain: graded by PCC (tanh in bfloat16 before the MX encode)
        measured = pcc(got, once)
        assert measured >= 0.997, f"{mx} {case}: PCC {measured:.5f}"
    else:
        exact = (got == once).double().mean().item()
        assert exact >= 0.99, f"{mx} {case}: {exact:.4f} exact"


def test_kernel_rings_and_dest(device):
    """Host-side: the rings the program writes itself are bfloat16 beside MX operands, and MX operands keep the 32-bit
    DEST (other dtypes the caller's)."""
    a = _put(torch.randn((1, 1, 32, 64)), device, ttnn.mxfp4)
    fmt = kernel_tile_format(a)
    assert fmt.dtype == ttnn.bfloat16 and fmt.buffer_page_size() == ttnn.tile_size(ttnn.bfloat16)
    bf = _put(torch.randn((1, 1, 32, 64)), device, ttnn.bfloat16)
    assert kernel_tile_format(bf) is bf
    assert dest_config_for(a, _config(False)).fp32_dest_acc_en
    assert not dest_config_for(bf, _config(False)).fp32_dest_acc_en
    assert dest_config_for(bf, _config(True)).fp32_dest_acc_en


def test_mx_operands_in_one_session(device):
    """The op after another program and before one of tt-metal's own, in one device session (the ring protocols'
    hand-over): an MX add after a bfloat16 number add, then a tt-metal untilize of a bfloat16 add after it."""
    torch.manual_seed(11)
    shape = (1, 1, 64, 128)
    x = _put(torch.randn(shape), device, ttnn.bfloat16)
    first = add(x, 0.5)
    a, b = _put(torch.randn(shape), device, ttnn.mxint8), _put(torch.randn(shape), device, ttnn.mxint8)
    reference = ttnn.to_torch(a).double() + ttnn.to_torch(b).double()
    assert _exact(add(a, b), reference, ttnn.mxint8) >= 0.99
    mixed = add(a, 0.25, dtype=ttnn.bfloat16)
    rm = ttnn.to_layout(mixed, ttnn.ROW_MAJOR_LAYOUT)
    expected = (ttnn.to_torch(a).double() + 0.25).to(torch.bfloat16).double()
    assert torch.equal(ttnn.to_torch(rm).double(), expected)
    assert torch.allclose(ttnn.to_torch(first).double(), ttnn.to_torch(x).double() + 0.5, atol=0.02)

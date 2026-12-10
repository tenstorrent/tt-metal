# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""An MX result beside a number, in a shape that is not tile-aligned.

An MX block is 32 values in face order (two 16-wide face rows) with one shared scale, so the padding of an edge tile
shares blocks with real values. The host's encoding of the reference has 0 there; a Scalar-broadcast add would put
`0 + number`. Edge mode (add_program_artifacts.number_edge, kernels/add_number_edge.hpp) adds the number to an edge
tile only where it is real: a Row broadcast of a row tile on the W edge, a Col broadcast of a column tile on the H edge
(odd H % 32), the corner in DEST; interior tiles keep the Scalar broadcast.

The inputs make a wrong padding show: a = -4 + 0.1 * normal and the number 4, so the real sums are small and a
padding of 4 would set the scale of every edge block (with the padding left at 0 + n, [32, 17] mxint2 is 0.974 exact).
An MX result is held to this: at least 99% of the elements equal the reference rounded to the MX format.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.add.add_test_utils import as_stored, number_as_computed, pcc, put
from ttnn.operations.generated.add import add
from ttnn.operations.generated.add.axes import MX
from ttnn.operations.generated.add.add import _dispatch, default_compute_kernel_config
from ttnn.operations.generated.add.add_program_artifacts import TILE_HW, core_set_for, number_edge, select_regime

NUMBER = 4.0
SHAPES = {
    "w_edge": (32, 17),  # one tile, every block of face 1 two real columns and padding
    "h_edge": (17, 64),  # odd H % 32: row 16 shares its blocks with padding row 17
    "corner": (1, 1, 17, 50),  # both edges, the corner in DEST
    "images": (2, 3, 49, 70),  # every kind of tile, over images, on several clusters and NEOs
}


def _config(fp32):
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=fp32, math_approx_mode=False
    )


def _cancelling(shape, seed=0):
    torch.manual_seed(seed)
    return torch.randn(shape) * 0.1 - NUMBER


def _exact(out, reference, mx, in_dtype):
    """The fraction of elements equal to the reference rounded to `mx` (from bfloat16 operands either rounding)."""
    assert out.dtype == mx and out.layout == ttnn.TILE_LAYOUT
    got = ttnn.to_torch(out).double()
    rounded = as_stored(reference.float(), mx).double()
    if in_dtype == ttnn.bfloat16:
        twice = as_stored(reference.to(torch.bfloat16).float(), mx).double()
        rounded = torch.where(got == twice, twice, rounded)
    return (got == rounded).double().mean().item()


def test_edge_mode_taken(device):
    """Host: edge mode only for an MX result with W % 32 != 0 or an odd H % 32."""

    def edge(shape, dtype):
        return number_edge(put(torch.zeros(shape), device, dtype))

    assert edge((32, 17), ttnn.mxint8) == (17, TILE_HW)
    assert edge((17, 64), ttnn.mxint8) == (TILE_HW, 17)
    assert edge((1, 1, 17, 50), ttnn.mxint8) == (18, 17)
    assert edge((18, 64), ttnn.mxint8) is None  # an even H remainder: whole padding blocks
    assert edge((1, 1, 64, 128), ttnn.mxint8) is None  # aligned: the Scalar path, unchanged
    assert edge((32, 17), ttnn.bfloat16) is None  # no MX encode of the result


# the 16-bit accumulator on the one-tile W edge and the corner (MX operands keep a 32-bit DEST: dest_config_for())
CASES = [*((case, True) for case in SHAPES), ("w_edge", False), ("corner", False)]


@pytest.mark.parametrize("case,fp32", CASES, ids=[f"{c}-{'dest32' if f else 'dest16'}" for c, f in CASES])
@pytest.mark.parametrize("mx", MX, ids=[d.name.lower() for d in MX])
def test_mx_number_edges(device, mx, case, fp32):
    a = put(_cancelling(SHAPES[case]), device, mx)
    reference = ttnn.to_torch(a).double() + number_as_computed(NUMBER, mx)
    exact = _exact(add(a, NUMBER, compute_kernel_config=_config(fp32)), reference, mx, mx)
    assert exact >= 0.99, f"{mx} {case}: {exact:.4f} of the elements equal the sum rounded to it"


@pytest.mark.parametrize("word", ["L1", "height", "width", "block"])
@pytest.mark.parametrize("mx", [ttnn.mxint2, ttnn.mxfp4], ids=["mxint2", "mxfp4"])
def test_mx_number_edge_placements(device, mx, word):
    """The stream regime from L1, and in place on every sharding (the result placed like a)."""
    a = put(_cancelling((1, 1, 113, 50), seed=1), device, mx, word)
    reference = ttnn.to_torch(a).double() + NUMBER
    if word != "L1":
        assert select_regime("number", (a, NUMBER, a), core_set_for(device)) == "sharded_in_place"
    out = add(a, NUMBER)
    assert out.memory_config() == a.memory_config()
    exact = _exact(out, reference, mx, mx)
    assert exact >= 0.99, f"{mx} {word}: {exact:.4f} exact"


@pytest.mark.parametrize(
    "case",
    ["bf16_to_mx", "f32_to_mx", "relu_on_a", "relu_on_sum", "tanh_on_sum"],
)
def test_mx_number_edge_paths(device, case):
    """An MX `dtype=` result of bfloat16 / float32 operands (float32 adds in DEST), an operand
    list (the add in DEST) and a sum list (RELU in the packer, any other a vector-unit element)."""
    shape = (1, 1, 17, 50)
    in_dtype = {"bf16_to_mx": ttnn.bfloat16, "f32_to_mx": ttnn.float32}.get(case, ttnn.mxint8)
    kwargs = {"dtype": ttnn.mxint8} if in_dtype != ttnn.mxint8 else {}
    torch.manual_seed(5)
    a = put(torch.randn(shape) if "relu" in case or "tanh" in case else _cancelling(shape, 5), device, in_dtype)
    ta = ttnn.to_torch(a).double()
    n = number_as_computed(NUMBER if "relu" not in case and "tanh" not in case else -0.75, in_dtype)
    if case == "relu_on_a":
        out, reference = add(a, float(n), input_tensor_a_activations=[ttnn.UnaryOpType.RELU]), torch.relu(ta) + n
    elif case == "relu_on_sum":
        out, reference = add(a, float(n), activations=[ttnn.UnaryOpType.RELU]), torch.relu(ta + n)
    elif case == "tanh_on_sum":
        out, reference = add(a, float(n), activations=[ttnn.UnaryOpType.TANH]), torch.tanh(ta + n)
    else:
        out, reference = add(a, float(n), **kwargs), ta + n
    if case == "tanh_on_sum":  # a chain: graded by PCC (tanh in bfloat16 before the MX encode)
        measured = pcc(ttnn.to_torch(out), reference)
        assert measured >= 0.997, f"{case}: PCC {measured:.5f}"
        return
    exact = _exact(out, reference, ttnn.mxint8, in_dtype)
    assert exact >= 0.99, f"{case}: {exact:.4f} exact"


@pytest.mark.parametrize("threads", [(1, 1, 1), (1, 2, 1), (2, 4, 2), (4, 4, 1)], ids=lambda p: "R%dC%dW%d" % p)
def test_every_thread_ran(device, threads):
    """Every NEO walks its own tiles in runs of one kind: a NEO that did not run leaves its tiles at the sentinel."""
    shape = (8, 4, 113, 50)  # 256 tiles, 8 per cluster: every kind on every NEO's walk
    a = put(_cancelling(shape, 6), device, ttnn.mxint8)
    out = put(torch.full(shape, 1000.0), device, ttnn.mxint8)
    _dispatch(a, NUMBER, out, default_compute_kernel_config(), core_set_for(device), threads=threads)
    exact = _exact(out, ttnn.to_torch(a).double() + NUMBER, ttnn.mxint8, ttnn.mxint8)
    assert exact >= 0.99, f"{threads}: {exact:.4f} exact"


def test_one_device_session(device):
    """After another program and before one of tt-metal's own (the ring protocols' hand-over), in one session."""
    x = put(torch.randn(1, 1, 32, 64), device, ttnn.bfloat16)
    add(x, 0.5)
    a = put(_cancelling((1, 1, 17, 50), 7), device, ttnn.mxint8)
    out = add(a, NUMBER)
    exact = _exact(out, ttnn.to_torch(a).double() + NUMBER, ttnn.mxint8, ttnn.mxint8)
    assert exact >= 0.99, f"{exact:.4f} exact"
    y = add(x, x)
    got = ttnn.to_torch(ttnn.to_layout(y, ttnn.ROW_MAJOR_LAYOUT)).float()
    assert torch.allclose(got, (ttnn.to_torch(x).float() * 2), rtol=2**-7), (
        (got - ttnn.to_torch(x).float() * 2).abs().max()
    )

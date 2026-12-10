# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The 16-bit accumulator: `fp32_dest_acc_en=False`.

1. Precision per kernel path: bfloat16 operands summed in the 16-bit DEST, against the float64 sum of the stored
   operands rounded to bfloat16: within one ULP (a single rounding is not required of this accumulator). Every path
   that adds is covered: the FPU stream (DRAM, L1 bank-affine), the FPU broadcasts (row, column, scalar), a column
   beside a row (built in DEST on the vector unit), a number, the add on the vector unit for an operand activation,
   and the in-place sharded path (8-tile DEST groups, full sync).
2. The DEST group at the 16-bit DEST: a NEO share of more than 8 tiles in place (full-sync groups of 16) and the
   stream with SYNC_TILES above the 32-bit group.
3. float32 operands with the 16-bit DEST are refused.
4. One device session: a 32-bit-DEST call before, a tt-metal program (to_layout) after.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.add.add_test_utils import put, bfloat16_ulps
from ttnn.operations._op_contract import SupportRefusal
from ttnn.operations.generated.add import add
from ttnn.operations.generated.add.add import _dispatch, default_compute_kernel_config
from ttnn.operations.generated.add.add_program_artifacts import core_set_for

DEST16 = ttnn.ComputeConfigDescriptor(
    math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False, math_approx_mode=False
)
RELU = [ttnn.UnaryOpType.RELU]

# id -> (a shape, b shape or a number, placement of a and b, keyword arguments)
CASES = {
    "stream_dram": ((1, 1, 400, 128), None, "DRAM", {}),
    "stream_l1": ((1, 2, 8400), None, "L1", {}),
    "row_bcast": ((2, 4, 128, 512), (2, 4, 1, 512), "DRAM", {}),
    "col_bcast": ((1, 1, 64, 256), (1, 1, 64, 1), "DRAM", {}),
    "scalar_bcast": ((1, 1, 64, 128), (1, 1, 1, 1), "L1", {}),
    "col_beside_row": ((1, 1, 64, 1), (1, 1, 1, 256), "DRAM", {}),
    "number": ((1, 1, 64, 128), 0.3, "DRAM", {}),
    "operand_relu": ((1, 1, 64, 128), None, "DRAM", {"input_tensor_a_activations": RELU}),
    "height_in_place": ((1, 1, 2048, 256), None, "height", {}),
    "residual_into_a": ((1, 1, 49, 2048), None, "height", {"output_tensor": "a", "activations": RELU}),
}


def _put(t, device, word, dtype=ttnn.bfloat16):
    return put(t, device, dtype, word)


def _run(device, case, config=DEST16, seed=0):
    a_shape, b_shape, word, kwargs = CASES[case]
    torch.manual_seed(seed)
    ta = torch.randn(a_shape, dtype=torch.float32).to(torch.bfloat16)
    a = _put(ta, device, word)
    if isinstance(b_shape, float):
        tb, b = torch.tensor(b_shape).to(torch.bfloat16), b_shape
    else:
        tb = torch.randn(b_shape or a_shape, dtype=torch.float32).to(torch.bfloat16)
        b = _put(tb, device, word)
    kwargs = dict(kwargs)
    if kwargs.get("output_tensor") == "a":
        kwargs["output_tensor"] = a
    got = ttnn.to_torch(add(a, b, compute_kernel_config=config, **kwargs)).double()
    xa, xb = ta.double(), tb.double()
    if "input_tensor_a_activations" in kwargs:
        xa = torch.relu(xa)
    expected = xa + xb
    if "activations" in kwargs:
        expected = torch.relu(expected)
    return got, expected


@pytest.mark.parametrize("case", list(CASES))
def test_dest16_within_one_ulp(device, case):
    got, expected = _run(device, case)
    ulp = bfloat16_ulps(got, expected)
    assert int(ulp.max()) <= 1, f"{int((ulp > 1).sum())} elements are more than one bfloat16 ULP from the sum"


@pytest.mark.parametrize("sync_tiles", [8, 16])
def test_dest16_wide_groups_on_the_stream(device, sync_tiles):
    """SYNC_TILES above the 32-bit DEST group (4): the chain clamps the group to the 16-bit DEST_AUTO_LIMIT (8)."""
    torch.manual_seed(1)
    shape = (1, 1, 1024, 256)
    ta, tb = (torch.randn(shape, dtype=torch.float32).to(torch.bfloat16) for _ in range(2))
    a, b = _put(ta, device, "DRAM"), _put(tb, device, "DRAM")
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    _dispatch(a, b, out, DEST16, core_set_for(device), sync_tiles=sync_tiles)
    got = ttnn.to_torch(out).double()
    assert int(bfloat16_ulps(got, ta.double() + tb.double()).max()) <= 1


def test_float32_dest16_refused(device, expect_error):
    """float32 operands with the 16-bit DEST are legal but lossy: refused."""
    t = torch.randn((1, 1, 32, 64))
    a, b = _put(t, device, "DRAM", ttnn.float32), _put(t, device, "DRAM", ttnn.float32)
    with expect_error(SupportRefusal, "add: unsupported combination"):
        add(a, b, compute_kernel_config=DEST16)


def test_dest16_session_between_programs(device):
    """A 32-bit-DEST call before, a tt-metal program (to_layout) after, in one session."""
    got32, expected = _run(device, "stream_dram", config=default_compute_kernel_config())
    got16, _ = _run(device, "height_in_place")
    a_shape = CASES["stream_dram"][0]
    torch.manual_seed(0)
    ta = torch.randn(a_shape).to(torch.bfloat16)
    a = _put(ta, device, "DRAM")
    out = add(a, a, compute_kernel_config=DEST16)
    rm = ttnn.to_torch(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)).double()
    assert torch.equal(rm, (ta.double() * 2).to(torch.bfloat16).double())
    assert torch.equal(got32, expected.to(torch.bfloat16).double())

# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""float32 operands (add_program_artifacts.uses_sfpu_add).

A float32 result of float32 operands, and a bfloat16 result of them, must equal the float64 sum of the stored operands
rounded once to the output dtype, bit for bit. The add runs on the vector unit in the 32-bit DEST with both rings
unpacked straight to DEST, over every regime of placement and broadcast:

1. Exact on every regime and thread plan, into a sentinel (every thread ran): interleaved DRAM and L1, the row
   broadcast in both operand orders, height- and width-sharded in place, the block knobs turned.
2. NaN and infinity where IEEE arithmetic puts them, and overflow to infinity.
3. float32 operands into a bfloat16 result (`dtype=`), with Qwen's row broadcast.
4. float32 with a 16-bit DEST is refused.
5. One device session: a tt-metal program before, an untagged one (to_layout) after.
"""

import math

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.add.add_test_utils import SENTINEL, put
from ttnn.operations._op_contract import SupportRefusal
from ttnn.operations.generated.add import add
from ttnn.operations.generated.add.add import _dispatch, default_compute_kernel_config
from ttnn.operations.generated.add.add_program_artifacts import core_set_for, create_program_artifacts


def _put(t, device, word, dtype=ttnn.float32):
    return put(t, device, dtype, word)


def _exact(got, ta, tb, dtype=torch.float32):
    """Bit for bit the float64 sum rounded once to `dtype` (NaN where it is NaN)."""
    expected = (ta.double() + tb.double()).to(dtype)
    assert got.dtype == dtype and got.shape == expected.shape
    assert not (got == SENTINEL).any(), f"{int((got == SENTINEL).sum())} elements were never written"
    nan = torch.isnan(expected)
    assert torch.equal(torch.isnan(got), nan)
    diff = got[~nan] != expected[~nan]
    assert not diff.any(), f"{int(diff.sum())} of {diff.numel()} elements differ"


# (a shape, b shape, placement of the operands, placement of the result, thread plan or None: the op's choice)
CASES = {
    "dram-111": ((1, 1, 256, 512), None, "DRAM", "DRAM", (1, 1, 1)),
    "dram-442": ((1, 1, 256, 512), None, "DRAM", "DRAM", (4, 4, 2)),
    "l1-chosen": ((1, 2, 33600), None, "L1", "L1", None),  # 1050 tiles in L1: L1_THREAD_PLAN (2, 4, 2)
    "ragged": ((1, 1, 17, 50), None, "DRAM", "DRAM", None),
    "row-b": ((2, 1, 128, 256), (2, 1, 1, 256), "DRAM", "DRAM", None),
    "row-b-l1-242": ((2, 4, 128, 512), (2, 4, 1, 512), "L1", "L1", (2, 4, 2)),
    "row-a": ((1, 512), (128, 512), "DRAM", "DRAM", None),  # a is the row operand (swapped)
    "height": ((1, 1, 2048, 256), None, "height", "height", None),  # borrowed in place, C = 4
    "width": ((1, 1, 2048, 256), None, "width", "width", None),
    "height-into-dram": ((1, 1, 2048, 256), None, "height", "DRAM", None),  # out streamed
}


@pytest.mark.parametrize("case", list(CASES))
def test_exact_every_regime(device, case):
    a_shape, b_shape, ops, res, threads = CASES[case]
    b_shape = b_shape or a_shape
    torch.manual_seed(0)
    ta, tb = torch.randn(a_shape) * 100, torch.randn(b_shape) * 0.01  # exponents far apart: tf32 would round
    a, b = _put(ta, device, ops), _put(tb, device, ops)
    out_shape = torch.broadcast_shapes(a_shape, b_shape)
    out = _put(torch.full(out_shape, SENTINEL), device, res)
    knobs = {} if threads is None else {"threads": threads}
    spec, _, _ = create_program_artifacts(
        a, b, out, default_compute_kernel_config(), core_set=core_set_for(device), **knobs
    )
    compute = next(k for k in spec.kernels if k.unique_id == "compute")
    if threads is not None:
        assert compute.num_threads == threads[1]
    _dispatch(a, b, out, default_compute_kernel_config(), core_set_for(device), **knobs)
    _exact(ttnn.to_torch(out), ta, tb)


@pytest.mark.parametrize(
    "knobs",
    [{"sync_tiles": 2}, {"sync_tiles": 4, "threads": (2, 4, 2)}, {"max_block_tiles": 3, "ring_depth_per_neo": 4}],
    ids=lambda k: "-".join(f"{key}={value}" for key, value in k.items()),
)
@pytest.mark.parametrize("shapes", [((1, 2, 8400), None), ((2, 4, 128, 512), (2, 4, 1, 512))], ids=["stream", "row"])
def test_knobs_turned(device, knobs, shapes):
    """The block knobs stay live on the SFPU path: a DEST group of two operand slots per tile (the chain clamps
    the group to the 32-bit DEST), several blocks per NEO, deeper rings."""
    a_shape, b_shape = shapes
    b_shape = b_shape or a_shape
    torch.manual_seed(1)
    ta, tb = torch.randn(a_shape), torch.randn(b_shape)
    a, b = _put(ta, device, "L1"), _put(tb, device, "L1")
    out = _put(torch.full(torch.broadcast_shapes(a_shape, b_shape), SENTINEL), device, "L1")
    if shapes[1] is None:  # the stream's knobs: pinned, since H = 2 takes valid_rows by default
        knobs = dict(knobs, regime="interleaved_stream")
    _dispatch(a, b, out, default_compute_kernel_config(), core_set_for(device), **knobs)
    _exact(ttnn.to_torch(out), ta, tb)


def test_special_values_and_overflow(device):
    """Every pair of 1.5, -2, +0, -0, +inf, -inf, NaN; then finite sums beyond the largest float32."""
    values = (1.5, -2.0, 0.0, -0.0, math.inf, -math.inf, math.nan)
    pairs = [(x, y) for x in values for y in values]
    v = torch.tensor([pairs[i % len(pairs)] for i in range(32 * 32)], dtype=torch.float32)
    ta, tb = v[:, 0].reshape(32, 32), v[:, 1].reshape(32, 32)
    _exact(ttnn.to_torch(add(_put(ta, device, "DRAM"), _put(tb, device, "DRAM"))), ta, tb)
    torch.manual_seed(42)
    top = torch.finfo(torch.float32).max

    def near_top(shape):
        return torch.where(torch.rand(shape) < 0.5, -1.0, 1.0) * (0.6 + 0.4 * torch.rand(shape)) * top

    ta, tb = near_top((1, 1, 32, 64)), near_top((1, 1, 32, 64))
    got = ttnn.to_torch(add(_put(ta, device, "DRAM"), _put(tb, device, "DRAM")))
    _exact(got, ta, tb)
    assert torch.isinf(got).any()


@pytest.mark.parametrize("b_shape", [(1, 1, 128, 512), (512,)], ids=["same", "qwen-bias"])
def test_into_bfloat16(device, b_shape):
    """float32 + float32 -> bfloat16 (`dtype=`): one rounding, from the 32-bit DEST, exact."""
    torch.manual_seed(2)
    ta, tb = torch.randn(1, 1, 128, 512), torch.randn(b_shape)
    out = add(
        _put(ta, device, "DRAM"), _put(tb, device, "DRAM"), memory_config=ttnn.DRAM_MEMORY_CONFIG, dtype=ttnn.bfloat16
    )
    assert out.dtype == ttnn.bfloat16
    _exact(ttnn.to_torch(out), ta, tb, torch.bfloat16)


def test_float32_with_16_bit_dest_refused(device, expect_error):
    """float32 operands with fp32_dest_acc_en=False are refused (EXCLUSIONS)."""
    t = torch.randn(1, 1, 32, 64)
    a, b = _put(t, device, "DRAM"), _put(t, device, "DRAM")
    config = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False)
    with expect_error(SupportRefusal, "add: unsupported combination"):
        add(a, b, compute_kernel_config=config)


def test_device_session_after_and_before_tt_metal_programs(device):
    """softmax before, to_layout (an untagged untilize) after the float32 add, interleaved, broadcast and sharded,
    then a bfloat16 add after them (the unpack mode of the rings goes back to the default)."""
    ts = torch.randn((1, 1, 64, 128), dtype=torch.bfloat16)
    ttnn.experimental.quasar.softmax(_put(ts, device, "DRAM", ttnn.bfloat16), dim=-1)
    for a_shape, b_shape, word in (
        ((1, 1, 256, 256), (1, 1, 256, 256), "DRAM"),
        ((1, 1, 256, 256), (1, 1, 1, 256), "DRAM"),
        ((1, 1, 256, 256), (1, 1, 256, 256), "height"),
    ):
        torch.manual_seed(3)
        ta, tb = torch.randn(a_shape), torch.randn(b_shape)
        out = add(_put(ta, device, word), _put(tb, device, word))
        row_major = ttnn.to_torch(ttnn.from_device(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT)))
        _exact(row_major, ta, tb)
    ta, tb = torch.randn(1, 1, 64, 128, dtype=torch.bfloat16), torch.randn(1, 1, 64, 128, dtype=torch.bfloat16)
    got = ttnn.to_torch(add(_put(ta, device, "L1", ttnn.bfloat16), _put(tb, device, "L1", ttnn.bfloat16))).float()
    assert torch.allclose(got, (ta.float() + tb.float()).to(torch.bfloat16).float(), rtol=2**-7, atol=1e-6)

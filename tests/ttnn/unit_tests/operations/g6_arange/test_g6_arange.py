# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for g6_arange (immutable spec — do not modify).

g6_arange(start, end, step=1, *, dtype, layout=ROW_MAJOR, device) makes a new
rank-1 DRAM-interleaved tensor equal, bit for bit on the logical values, to
torch.arange(start, end, step) in float32 (or int64 cast to uint32 for uint32).

The op's TOLERANCES entry is ("exact", None) for every dtype
(eval/golden_tests/g6_arange/helpers.py), so values are compared with
torch.equal on the raw 32-bit words; no PCC / relative-RMS gate applies.

Cases are the production calls of feature_spec.INPUTS plus the cases the spec's
rules require (scalars, dirty destination, program-cache order, new storage,
refused calls) — BB-22. Cells outside the op's current SUPPORTED (uint32 /
ROW_MAJOR in Phase 0) must be refused with a support refusal and xfail here;
once supported they must be bit-exact.
"""

import pytest
import torch

import ttnn
from ttnn.operations._op_contract import SupportRefusal
from ttnn.operations.g6_arange import g6_arange

torch.manual_seed(42)  # the op has no random input; kept for suite uniformity

POISON_WORD = 0x7F7F7F7F


# --- reference ---------------------------------------------------------------


def torch_reference(start, end, step, dtype):
    if dtype == ttnn.float32:
        return torch.arange(start, end, step, dtype=torch.float32)
    return torch.arange(start, end, step, dtype=torch.int64).to(torch.uint32)


def to_bits(t):
    return t.contiguous().view(torch.int32).reshape(-1)


def device_tensors(t):
    try:
        parts = ttnn.get_device_tensors(t)
    except Exception:  # noqa: BLE001 — single-device tensor
        return [t]
    return list(parts) if parts else [t]


def call_op(start, end, step, dtype, layout, device):
    """Call as production does: step only when != 1, layout only when not ROW_MAJOR."""
    args = [start, end] + ([step] if step != 1 else [])
    kwargs = {"dtype": dtype, "device": device}
    if layout != ttnn.ROW_MAJOR_LAYOUT:
        kwargs["layout"] = layout
    return g6_arange(*args, **kwargs)


def call_or_xfail(start, end, step, dtype, layout, device):
    try:
        return call_op(start, end, step, dtype, layout, device)
    except SupportRefusal as exc:
        pytest.xfail(f"outside current SUPPORTED: {exc}")


def check_output(out, start, end, step, dtype, layout):
    expected = torch_reference(start, end, step, dtype)
    assert tuple(out.shape) == tuple(expected.shape), f"shape {tuple(out.shape)} != {tuple(expected.shape)}"
    assert out.dtype == dtype
    assert out.layout == layout
    mc = out.memory_config()
    assert mc.buffer_type == ttnn.BufferType.DRAM
    assert mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    e_bits = to_bits(expected)
    bits_per_device = []
    for index, part in enumerate(device_tensors(out)):
        actual = ttnn.to_torch(part).reshape(-1)
        assert actual.numel() == e_bits.numel(), f"device {index}: {actual.numel()} elements"
        a_bits = to_bits(actual)
        if not torch.equal(a_bits, e_bits):
            diff = (a_bits != e_bits).nonzero().reshape(-1)
            first = int(diff[0])
            pytest.fail(
                f"device {index}: {diff.numel()} of {e_bits.numel()} words differ; first at {first}: "
                f"got {int(a_bits[first]) & 0xFFFFFFFF:#010x} expected {int(e_bits[first]) & 0xFFFFFFFF:#010x}"
            )
        bits_per_device.append(a_bits)
    return bits_per_device


F32, U32 = ttnn.float32, ttnn.uint32
TILE, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT

# (start, end, step, dtype, layout)
PRODUCTION = [
    pytest.param(0, 64, 1, F32, TILE, id="c1_f32_tile_0_64"),
    pytest.param(3, 32, 32, U32, RM, id="c2_u32_rm_3_32_32"),
    pytest.param(24, 32, 32, U32, RM, id="c3_u32_rm_24_32_32"),
    pytest.param(14, 32, 32, U32, RM, id="c4_u32_rm_14_32_32"),
]

SCALARS = [
    pytest.param(5, 133, 2, F32, TILE, id="f32_tile_5_133_2"),  # 64 elements, two tiles
    pytest.param(-7, 121, 4, F32, TILE, id="f32_tile_m7_121_4"),  # 32 elements, negatives, one tile
    # Refinement 1: R-RM and uint32 beyond the 1-element production calls
    pytest.param(5, 133, 2, F32, RM, id="f32_rm_5_133_2"),  # 64 elements, two RM runs on two cores
    pytest.param(0, 100, 3, U32, TILE, id="u32_tile_0_100_3"),  # 34 elements, ragged second tile
    pytest.param(7, 300007, 1, U32, RM, id="u32_rm_7_300007_multicore_ragged"),  # 9375 units over the grid, ragged tail
    pytest.param(-50, 70001, 7, F32, RM, id="f32_rm_m50_70001_7_ragged"),
]


# --- value tests ---------------------------------------------------------------


@pytest.mark.parametrize("start, end, step, dtype, layout", PRODUCTION + SCALARS)
def test_g6_arange_values(device, start, end, step, dtype, layout):
    out = call_or_xfail(start, end, step, dtype, layout, device)
    check_output(out, start, end, step, dtype, layout)


def test_g6_arange_positive_zero(device):
    """The first value of arange(0, 64) is +0.0 (word 0x00000000), never -0.0."""
    out = call_op(0, 64, 1, F32, TILE, device)
    for part in device_tensors(out):
        assert int(to_bits(ttnn.to_torch(part))[0]) == 0


# --- dirty destination (spec rule 1) ---------------------------------------------


def _poison(n, dtype, layout, device):
    words = torch.full((n,), POISON_WORD, dtype=torch.int32)
    host = words.view(torch.float32) if dtype == F32 else words  # int32 words for uint32, as the golden helper does
    return ttnn.from_torch(host, dtype=dtype, layout=layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)


@pytest.mark.parametrize(
    "start, end, step, dtype, layout",
    [
        pytest.param(0, 64, 1, F32, TILE, id="c1_f32_tile"),
        pytest.param(3, 32, 32, U32, RM, id="c2_u32_rm"),
    ],
)
def test_g6_arange_dirty_destination(device, start, end, step, dtype, layout):
    n = torch_reference(start, end, step, dtype).numel()
    results = []
    for attempt in range(2):
        poison = _poison(n, dtype, layout, device)
        address = poison.buffer_address()
        ttnn.deallocate(poison)
        out = call_or_xfail(start, end, step, dtype, layout, device)
        assert out.buffer_address() == address, (
            f"call {attempt + 1}: output at {out.buffer_address():#x}, poisoned range at {address:#x}; "
            "the output must be allocated on the freed range so unwritten elements show"
        )
        results.append(check_output(out, start, end, step, dtype, layout))
        ttnn.deallocate(out)
    for first, second in zip(*results):
        assert torch.equal(first, second), "two calls on the same inputs differ bitwise (BB-06)"


# --- program cache order (spec rule 5) ---------------------------------------------


def test_g6_arange_cache_order_float32(device):
    """Same shape/dtype/layout, different start/step: a cached program must use the call's scalars."""
    sequence = [(0, 64, 1), (5, 133, 2), (0, 64, 1), (5, 133, 2)]
    for start, end, step in sequence:
        out = call_op(start, end, step, F32, TILE, device)
        check_output(out, start, end, step, F32, TILE)


def test_g6_arange_cache_order_uint32(device):
    """The three uint32 production calls differ in start alone."""
    sequence = [(3, 32, 32), (24, 32, 32), (14, 32, 32), (3, 32, 32)]
    for start, end, step in sequence:
        out = call_or_xfail(start, end, step, U32, RM, device)
        check_output(out, start, end, step, U32, RM)


# --- new storage per call ---------------------------------------------------------


def test_g6_arange_new_storage(device):
    a = call_op(0, 64, 1, F32, TILE, device)
    b = call_op(0, 64, 1, F32, TILE, device)
    assert a.buffer_address() != b.buffer_address(), "each call must return newly allocated storage"
    check_output(a, 0, 64, 1, F32, TILE)
    check_output(b, 0, 64, 1, F32, TILE)


# --- refused calls (Validation section) ----------------------------------------------
# Refinement 2 (g6_arange answers every ttnn.arange call): the op refuses exactly what stock ttnn.arange
# refuses, with the same kind of error, plus the three forms the read-only golden suite pins as refused
# (bool start, empty range, uint32 outside [0, 2**32)) although stock answers them (Refinement 2b). Forms the
# Phase-0 contract refused but stock answers (bfloat16, device=None) are in test_g6_arange_now_answered below;
# the full stock comparison is test_g6_arange_ttnn_calls.py.


@pytest.mark.parametrize(
    "args, kwargs",
    [
        pytest.param((0.0, 64), {"dtype": F32, "layout": TILE}, id="float_start"),
        pytest.param((0, 64.0), {"dtype": F32, "layout": TILE}, id="float_end"),
        pytest.param((0, 64, 1.0), {"dtype": F32, "layout": TILE}, id="float_step"),
        pytest.param((0, 64, 0), {"dtype": F32, "layout": TILE}, id="step_zero"),
        # golden-contract refusals (stock answers these; the read-only golden suite pins them as refused)
        pytest.param((True, 64), {"dtype": F32, "layout": TILE}, id="bool_start"),
        pytest.param((5, 5), {"dtype": F32, "layout": TILE}, id="empty_result"),
        pytest.param((-1, 31), {"dtype": U32}, id="uint32_negative"),
        pytest.param((2**32 - 1, 2**32 + 1), {"dtype": U32}, id="uint32_overflow"),
        pytest.param((64, 0, 1), {"dtype": F32, "layout": TILE}, id="wrong_sign"),
        pytest.param((0, 64, -1), {"dtype": F32, "layout": TILE}, id="wrong_sign_negative_step"),
        pytest.param((0, 64), {"dtype": ttnn.bfloat8_b, "layout": TILE}, id="bad_dtype"),
        pytest.param((0, 64), {"dtype": F32, "layout": "tile"}, id="bad_layout"),
    ],
)
def test_g6_arange_refused(device, expect_error, args, kwargs):
    with expect_error((ValueError, RuntimeError, TypeError), ""):
        g6_arange(*args, device=device, **kwargs)


@pytest.mark.parametrize(
    "args, kwargs",
    [
        pytest.param((0, 64), {"dtype": ttnn.bfloat16, "layout": TILE}, id="bfloat16"),
    ],
)
def test_g6_arange_now_answered(device, args, kwargs):
    out = g6_arange(*args, device=device, **kwargs)
    ref = ttnn.arange(*args, device=device, **kwargs)
    assert list(out.shape) == list(ref.shape) and list(out.padded_shape) == list(ref.padded_shape)
    assert out.dtype == ref.dtype and out.layout == ref.layout
    assert torch.equal(ttnn.to_torch(ttnn.from_device(out)), ttnn.to_torch(ttnn.from_device(ref)))


def test_g6_arange_no_device_is_host_tensor():
    out = g6_arange(0, 64, dtype=F32, layout=TILE, device=None)
    assert not ttnn.is_tensor_storage_on_device(out)
    assert torch.equal(ttnn.to_torch(out), torch.arange(0, 64, dtype=torch.float32))

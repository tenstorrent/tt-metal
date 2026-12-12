# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for g6_slice (Phase 0: bfloat16, TILE, DRAM interleaved, host-list begins,
unit step). IMMUTABLE: the implementer must not modify this file.

g6_slice copies values, so the grade is bit-exact (helpers.TOLERANCES[bfloat16] == "exact"):
every output element must equal the PyTorch basic-indexing reference bit for bit.

Cases are production calls of eval/golden_tests/g6_slice/scenarios.py (by case id) and the
rule cases the spec requires (BB-22). Each built regime of op_design.md is pinned:
ALIGNED_COPY, ROW_SHIFT (dim r-2 begin inside a tile) and COL_SHIFT (dim r-1 begin inside a tile).
"""

import pytest
import torch

import ttnn
from ttnn.operations.g6_slice import g6_slice


# --- cases -------------------------------------------------------------------------------------
# (label, input shape, starts, ends, steps or None). Production case ids in the label.

ALIGNED_CASES = [
    ("p1405_lead_cut_r3", (2, 128, 64), [1, 0, 0], [2, 128, 64], [1, 1, 1]),
    ("p1394_lead_cut_r4", (2, 1, 128, 256), [1, 0, 0, 0], [2, 1, 128, 256], [1, 1, 1, 1]),
    ("p1400_lead_and_w_cut_r4", (2, 1, 128, 256), [1, 0, 0, 64], [2, 1, 128, 256], [1, 1, 1, 1]),
    ("p1442_w_cut_r3", (1, 64, 3584), [0, 0, 2048], [1, 64, 3584], [1, 1, 1]),
    ("p1443_w_cut_r4", (1, 1, 64, 256), [0, 0, 0, 64], [1, 1, 64, 256], [1, 1, 1, 1]),
    ("p192_single_row_r2", (32, 2560), [0, 0], [1, 2560], [1, 1]),
    ("p182_ragged_w_end_r2", (1, 256), [0, 0], [1, 196], [1, 1]),
    ("p181_ragged_h_end_r3", (1, 256, 128), [0, 0, 0], [1, 196, 128], [1, 1, 1]),
    ("p1155_lead_cut_w12", (16, 32, 12), [9, 0, 0], [16, 32, 12], [1, 1, 1]),
    ("p1732_w_begin_4128_ragged", (8, 1, 4160), [0, 0, 4128], [8, 1, 4140], [1, 1, 1]),
    ("p179_h_cut_multicore", (1, 2304, 3072), [0, 0, 0], [1, 2048, 3072], [1, 1, 1]),
    ("no_steps_r4", (1, 32, 64, 2048), [0, 0, 0, 1024], [1, 32, 64, 2048], None),
]

ROW_SHIFT_CASES = [
    ("p1459_row30", (1, 31, 5120), [0, 30, 0], [1, 31, 5120], [1, 1, 1]),
    ("p191_row196_r4", (1, 1, 256, 256), [0, 0, 196, 0], [1, 1, 197, 256], [1, 1, 1, 1]),
    ("p587_row4095_offset31", (16, 4096, 1280), [0, 4095, 0], [16, 4096, 1280], [1, 1, 1]),
    ("negative_begin_row", (1, 31, 5120), [0, -1, 0], [1, 31, 5120], [1, 1, 1]),
    # Rule case: two input tiles per output tile (rows 17..81).
    ("rule_two_tiles", (1, 1, 128, 64), [0, 0, 17, 0], [1, 1, 82, 64], None),
]

COL_SHIFT_CASES = [
    # Rule cases: a begin of dim r-1 inside a tile (contract: any begin position).
    ("rule_col_shift_16", (1, 64, 128), [0, 0, 16], [1, 64, 112], [1, 1, 1]),
    ("rule_col_and_row_shift", (1, 1, 64, 96), [0, 0, 5, 7], [1, 1, 60, 90], [1, 1, 1, 1]),
]

# Perf-focus production case P1 (#703): x (16, 4096, 8704) -> out (16, 4096, 4352).
LARGE_CASES = [
    ("p703_perf_focus", (16, 4096, 8704), [0, 0, 4352], [16, 4096, 8704], [1, 1, 1]),
]


# --- helpers -----------------------------------------------------------------------------------


def _reference(x, starts, ends, steps):
    steps = steps or [1] * x.dim()
    return x[tuple(slice(b, e, s) for b, e, s in zip(starts, ends, steps))]


def _bits(t):
    return t.contiguous().view(torch.int16)


def _run(device, shape, starts, ends, steps):
    torch.manual_seed(42)
    torch_x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    x = ttnn.from_torch(
        torch_x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    expected = _reference(torch_x, starts, ends, steps)

    if steps is None:
        out = g6_slice(x, starts, ends)
    else:
        out = g6_slice(x, starts, ends, steps)

    assert out.dtype == ttnn.bfloat16
    assert out.layout == ttnn.TILE_LAYOUT
    assert out.memory_config() == x.memory_config()
    assert tuple(out.shape) == tuple(expected.shape)
    actual = ttnn.to_torch(out)
    assert tuple(actual.shape) == tuple(expected.shape)
    diff = _bits(actual) != _bits(expected)
    assert not bool(diff.any()), (
        f"{int(diff.sum())} of {diff.numel()} elements differ bitwise; first at "
        f"{tuple(int(i) for i in diff.nonzero()[0])}"
    )
    return actual


def _ids(cases):
    return [c[0] for c in cases]


# --- tests -------------------------------------------------------------------------------------


@pytest.mark.parametrize("label,shape,starts,ends,steps", ALIGNED_CASES, ids=_ids(ALIGNED_CASES))
def test_g6_slice_aligned(device, label, shape, starts, ends, steps):
    _run(device, shape, starts, ends, steps)


@pytest.mark.parametrize("label,shape,starts,ends,steps", ROW_SHIFT_CASES, ids=_ids(ROW_SHIFT_CASES))
def test_g6_slice_row_shift(device, label, shape, starts, ends, steps):
    _run(device, shape, starts, ends, steps)


@pytest.mark.parametrize("label,shape,starts,ends,steps", COL_SHIFT_CASES, ids=_ids(COL_SHIFT_CASES))
def test_g6_slice_col_shift(device, label, shape, starts, ends, steps):
    _run(device, shape, starts, ends, steps)


@pytest.mark.parametrize("label,shape,starts,ends,steps", LARGE_CASES, ids=_ids(LARGE_CASES))
def test_g6_slice_perf_focus_case(device, label, shape, starts, ends, steps):
    _run(device, shape, starts, ends, steps)


def test_g6_slice_repeat_bit_identical(device):
    """BB-06: the same call twice gives bit-identical outputs."""
    shape, starts, ends, steps = (1, 1, 128, 64), [0, 0, 17, 0], [1, 1, 82, 64], [1, 1, 1, 1]
    first = _run(device, shape, starts, ends, steps)
    second = _run(device, shape, starts, ends, steps)
    assert torch.equal(_bits(first), _bits(second))


# --- host-side validation ----------------------------------------------------------------------


def _small_input(device):
    torch.manual_seed(42)
    t = torch.randn((1, 64, 64), dtype=torch.float32).to(torch.bfloat16)
    return ttnn.from_torch(
        t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


@pytest.mark.parametrize(
    "starts,ends,steps,kwargs",
    [
        ([0, 0], [1, 64, 64], [1, 1, 1], {}),  # starts length != rank
        ([0, 0, 0], [1, 64], [1, 1, 1], {}),  # ends length != rank
        ([0, 0, 0], [1, 64, 64], [1, 1], {}),  # steps length != rank
        ([0, 0, 0], [1, 64, 64], [1, 0, 1], {}),  # step below 1
        ([0, 10, 0], [1, 10, 64], [1, 1, 1], {}),  # empty dim
        ([0, 0, 0], [1, 64, 64], None, {"slice_dim": 1, "num_devices": 2}),  # with list begins
        ([0, 0, 0], [1, 64, 64], None, {"slice_dim": 1}),  # slice_dim without num_devices
    ],
    ids=["starts_len", "ends_len", "steps_len", "step_zero", "empty_dim", "slice_dim_with_list", "slice_dim_alone"],
)
def test_g6_slice_value_errors(device, expect_error, starts, ends, steps, kwargs):
    x = _small_input(device)
    with expect_error((ValueError, RuntimeError), ""):
        if steps is None:
            g6_slice(x, starts, ends, **kwargs)
        else:
            g6_slice(x, starts, ends, steps, **kwargs)


def test_g6_slice_strided_refused(device, expect_error):
    """step_mode "strided" is outside TARGET: a support refusal (NotImplementedError)."""
    x = _small_input(device)
    with expect_error(NotImplementedError, ""):
        g6_slice(x, [0, 0, 0], [1, 64, 64], [1, 2, 1])

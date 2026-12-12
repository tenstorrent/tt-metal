# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for g6_slice (Phase 0: bfloat16, TILE, DRAM interleaved, host-list begins,
unit steps; every alignment class, ranks 2..4).

IMMUTABLE: the implementer must not modify this file. It is the spec.

Cases are production calls of eval/golden_tests/g6_slice/scenarios.py (ids in the names) plus
the cases the spec's rules require (BB-22): two input tiles per output tile, a begin inside a
tile on both of the last two dims, a negative begin, a call without steps, and the host-side
validation errors. The grade is bit-exact (helpers.TOLERANCES[bfloat16] == "exact"): g6_slice
copies values, it computes nothing.

Each case pins one regime of op_design.md:
  R1 page_copy      begins tile-aligned on the last two dims (M may be ragged)
  R2 tile_assemble  a begin inside a tile on dim r-2 and/or r-1
"""

import pytest
import torch
import ttnn

from ttnn.operations.g6_slice import g6_slice


def pytorch_g6_slice(x, starts, ends, steps=None):
    """PyTorch basic indexing x[s0:e0:st0, ...]: the reference the op must match bit for bit."""
    steps = steps if steps is not None else [1] * x.dim()
    return x[tuple(slice(b, e, s) for b, e, s in zip(starts, ends, steps))]


def _run(device, shape, starts, ends, steps, *, pass_steps=True):
    torch.manual_seed(42)
    torch_x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    x = ttnn.from_torch(
        torch_x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    if pass_steps:
        out = g6_slice(x, list(starts), list(ends), list(steps))
    else:
        out = g6_slice(x, list(starts), list(ends))

    expected = pytorch_g6_slice(torch_x, starts, ends, steps)

    assert out.dtype == x.dtype, f"dtype {out.dtype} != {x.dtype}"
    assert out.layout == x.layout, f"layout {out.layout} != {x.layout}"
    assert out.memory_config() == x.memory_config(), f"memory_config {out.memory_config()} != {x.memory_config()}"
    assert tuple(out.shape) == tuple(expected.shape), f"shape {tuple(out.shape)} != {tuple(expected.shape)}"

    actual = ttnn.to_torch(out)
    if not torch.equal(actual, expected):
        diff = actual != expected
        first = tuple(int(i) for i in diff.nonzero()[0])
        pytest.fail(f"{int(diff.sum())} of {diff.numel()} elements differ, first at {first}")
    return out, actual


# (id, shape, starts, ends, steps)
CASES = [
    # --- R1 page_copy (tile-aligned begins) ---
    ("p621_r4_dim0_and_lastdim", (16, 1, 4096, 256), (15, 0, 0, 64), (16, 1, 4096, 256), (1, 1, 1, 1)),
    ("p654_r3_dim0", (16, 4096, 64), (15, 0, 0), (16, 4096, 64), (1, 1, 1)),
    ("p179_r3_rows_aligned", (1, 2304, 3072), (0, 0, 0), (1, 2048, 3072), (1, 1, 1)),
    ("p819_r3_cols_h_ragged", (1, 3844, 3584), (0, 0, 2048), (1, 3844, 3584), (1, 1, 1)),
    ("p705_r3_w12_dim0", (16, 4096, 12), (9, 0, 0), (16, 4096, 12), (1, 1, 1)),
    ("p182_r2_w_ragged", (1, 256), (0, 0), (1, 196), (1, 1)),
    ("p192_r2_one_row", (32, 2560), (0, 0), (1, 2560), (1, 1)),
    # --- R2 tile_assemble (begin inside a tile) ---
    ("p587_r3_row4095", (16, 4096, 1280), (0, 4095, 0), (16, 4096, 1280), (1, 1, 1)),
    ("p191_r4_row196", (1, 1, 256, 256), (0, 0, 196, 0), (1, 1, 197, 256), (1, 1, 1, 1)),
    ("p1175_r4_row15_wide", (1, 1, 16, 62080), (0, 0, 15, 0), (1, 1, 16, 62080), (1, 1, 1, 1)),
    # Rule case: rows 17..81, every output tile draws from two input tiles (rows).
    ("rule_two_tiles", (1, 1, 128, 64), (0, 0, 17, 0), (1, 1, 82, 64), (1, 1, 1, 1)),
    # Rule case: begin inside a tile on both last dims, up to four source tiles per output tile.
    ("rule_row_and_col_shift", (1, 1, 64, 128), (0, 0, 3, 5), (1, 1, 40, 77), (1, 1, 1, 1)),
    # Rule case: a negative begin counts from the end of its dim.
    ("rule_negative_begin", (1, 256), (0, -60), (1, 256), (1, 1)),
]


@pytest.mark.parametrize("case_id,shape,starts,ends,steps", CASES, ids=[c[0] for c in CASES])
def test_g6_slice(device, case_id, shape, starts, ends, steps):
    _run(device, shape, starts, ends, steps)


def test_g6_slice_no_steps(device):
    """steps omitted means every step is 1 (call pattern without steps)."""
    _run(device, (16, 4096, 64), (15, 0, 0), (16, 4096, 64), (1, 1, 1), pass_steps=False)


def test_g6_slice_repeat_bit_identical(device):
    """BB-06: the same call twice gives bit-identical outputs (R2 path)."""
    shape, starts, ends, steps = (1, 1, 256, 256), (0, 0, 196, 0), (1, 1, 197, 256), (1, 1, 1, 1)
    torch.manual_seed(42)
    torch_x = torch.randn(shape, dtype=torch.float32).to(torch.bfloat16)
    x = ttnn.from_torch(
        torch_x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    first = ttnn.to_torch(g6_slice(x, list(starts), list(ends), list(steps)))
    second = ttnn.to_torch(g6_slice(x, list(starts), list(ends), list(steps)))
    expected = pytorch_g6_slice(torch_x, starts, ends, steps)
    assert torch.equal(first, expected)
    assert torch.equal(second, first)


def _small_x(device):
    torch.manual_seed(42)
    t = torch.randn((1, 1, 64, 64), dtype=torch.float32).to(torch.bfloat16)
    return ttnn.from_torch(
        t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


@pytest.mark.parametrize(
    "starts,ends,steps,kwargs",
    [
        ([0, 0, 0], [1, 1, 64, 64], [1, 1, 1, 1], {}),  # starts length != rank
        ([0, 0, 0, 0], [1, 1, 64, 64], [1, 1, 1], {}),  # steps length != rank
        ([0, 0, 0, 0], [1, 1, 64, 64], [1, 1, 0, 1], {}),  # step below 1
        ([0, 0, 10, 0], [1, 1, 10, 64], [1, 1, 1, 1], {}),  # empty dim (M_2 == 0)
        ([0, 0, 0, 0], [1, 1, 64, 64], None, {"slice_dim": 2, "num_devices": 2}),  # slice_dim with list begins
        ([0, 0, 0, 0], [1, 1, 64, 64], None, {"slice_dim": 2}),  # slice_dim without num_devices
    ],
    ids=["starts_len", "steps_len", "step_zero", "empty_dim", "slice_dim_with_list", "slice_dim_alone"],
)
def test_g6_slice_validation(device, expect_error, starts, ends, steps, kwargs):
    x = _small_x(device)
    # Host-side refusal before any device work; the message text is the op's choice.
    with expect_error((ValueError, RuntimeError), ""):
        if steps is None:
            g6_slice(x, starts, ends, **kwargs)
        else:
            g6_slice(x, starts, ends, steps, **kwargs)

# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Refinement 3 — R1 row read modes on RM interleaved DRAM input (kernels/gen_avg_pool2d_common.hpp):
ROW_READ_DIRECT (bank runs land straight in the ring; the writer undoes the output permutation) and ROW_READ_RUNS
(bank runs staged, then scattered into the ring). Gated with the golden suite's own runner.
"""

import pytest
import torch
import ttnn

from eval.golden_tests.gen_avg_pool2d.helpers import run_gen_avg_pool2d

_BF16, _BF8 = ttnn.bfloat16, ttnn.bfloat8_b
_RM, _TILE = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
_I = ttnn.TensorMemoryLayout.INTERLEAVED
_DRAM = ttnn.BufferType.DRAM

CASES = [
    # (id, input shape, kernel, stride, padding, ceil_mode, count_include_pad, out_dtype, out_layout)
    # DIRECT, permuted (run_P = 4), RM output: the writer's page index undoes the permutation
    ("direct_perm_rm", (1, 256, 128, 64), (2, 2), (2, 2), (0, 0, 0, 0), False, True, _BF16, _RM),
    # DIRECT, kW < sW (gap phases never read), run_P = 2, RM output
    ("direct_gap_rm", (1, 512, 256, 64), (3, 3), (4, 4), (0, 0, 0, 0), False, True, _BF16, _RM),
    # DIRECT, run_P = 1 (identity permutation), RM output
    ("direct_identity_rm", (2, 512, 256, 32), (8, 8), (8, 8), (0, 0, 0, 0), False, True, _BF16, _RM),
    # DIRECT, permuted, TILE output in a block float (un-permute copy before tilize)
    ("direct_perm_bf8_tile", (1, 128, 128, 64), (2, 2), (2, 2), (0, 0, 0, 0), False, True, _BF8, _TILE),
    # RUNS (overlapping windows, padding, C % 32 != 0 -> 80 B sticks in 128 B pages), RM output
    ("runs_pad_unaligned_rm", (1, 256, 192, 40), (3, 3), (2, 2), (1, 1, 1, 1), False, True, _BF16, _RM),
    # RUNS, TILE stream output (Wo % 32 != 0), ceil mode
    ("runs_stream_tile", (16, 240, 50, 64), (3, 3), (2, 2), (1, 1, 1, 1), True, False, _BF16, _TILE),
]


@pytest.mark.parametrize(
    "shape, k, s, pad, ceil_mode, cip, out_dtype, out_layout",
    [c[1:] for c in CASES],
    ids=[c[0] for c in CASES],
)
def test_row_read_modes(device, shape, k, s, pad, ceil_mode, cip, out_dtype, out_layout):
    torch.manual_seed(0)
    run_gen_avg_pool2d(
        (shape, k, s, pad, ceil_mode, cip, None),
        device=device,
        entry="avg_pool2d",
        dtype=_BF16,
        output_dtype=out_dtype,
        layout=_RM,
        output_layout=out_layout,
        memory_layout=_I,
        buffer_type=_DRAM,
        input_form="flat",
    )
